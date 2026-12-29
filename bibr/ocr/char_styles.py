"""Inline formatting read from a PDF text layer: italic, bold, sub- and superscript.

:func:`page_char_styles` reads each printed glyph's font and baseline once per
page and keeps the styled ones, keyed by the centre of the glyph's tight box:
the same centre the page's char records carry (see
``bibr.ocr.native_text._build_page_char_records``), so the records need no new
field. :func:`styled_text_in_box` then reads a region's text the way
``_reconstruct_text_from_records`` does and returns it as a styled source
(:mod:`bibr.utils.inline_markup`), or None when nothing in the region is styled.

- Italic: the font descriptor's italic flag or a non-zero italic angle, or a
  font name that says italic, oblique or slanted, including the TeX (CMTI,
  CMMI, CMSL) and ``-It`` / ``.I`` naming conventions.
- Bold: a font weight of 600 or more, the descriptor's force-bold flag, or a
  font name that says bold, black, heavy or semibold (TeX: CMBX, CMB).
- Superscript and subscript: a glyph set at most 85% of the size of the full
  glyph beside it, with its baseline raised by at least 15% of that glyph's
  size (superscript) or lowered by at least 8% (subscript).
"""

from __future__ import annotations

import ctypes
import logging
import math
import re
from _ctypes import CFuncPtr
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from itertools import pairwise
from typing import NamedTuple

from bibr.ocr import _pdfium_bulk
from bibr.utils.inline_markup import BOLD, ITALIC, SUB, SUP, StyledText

logger = logging.getLogger(__name__)

_FLAG_ITALIC = 1 << 6
_FLAG_FORCE_BOLD = 1 << 18
# A subset font's name starts with six capitals and a plus ("ABCDEF+Times-Bold").
_SUBSET_PREFIX_RE = re.compile(r"^[A-Z]{6}\+")
# Advent keeps the glyphs beyond Latin-1 in fonts of their own, each named after its block
# of Unicode: "AdvOT2e364b11.I+fb" has the "fi" and "fl" of an italic.
_BLOCK_SUFFIX_RE = re.compile(r"\+[0-9a-f]{2}$")
_ITALIC_NAME_RE = re.compile(
    r"ital|oblique|slant|kursiv"
    # Adobe "-It", "-BoldIt", "-SemiboldIt", "-ItDisp"; Advent ".I", ".BI"
    r"|[-_,.](?:(?:bold|semi|demi|med(?:ium)?|light|book|reg(?:ular)?|cond(?:ensed)?|ext(?:ended)?|math|text|display|caption|subhead)?it(?:disp|capt|subh)?)$|\.b?i$"
    # TeX Computer Modern text, math and slanted italics; Latin Modern "LMRoman10-Italic"
    r"|^(?:cm|eu)(?:ti|mi|bxti|sl|bxsl|ssi|itt|mib)\d"
)
_BOLD_NAME_RE = re.compile(
    r"bold|black|heavy|semibd|demi"
    r"|[-_,.](?:bd|b|bi|medi|mediital)$"
    r"|^cm(?:bx|b|bxti|bxsl|ssbx|mib)\d"
)
# The weights a font name states between regular (4) and black (8). "Semibold"
# is looked for before "bold", which it contains.
_WEIGHT_NAMES = (
    (8, re.compile(r"black|heavy|extrabold|ultra(?!light)")),
    (6, re.compile(r"semi-?bold|semibd|demi")),
    (7, re.compile(r"bold|[-_,.](?:bd|b|bi)$")),
    (5, re.compile(r"medium|[-_.]md")),
)
_REGULAR_WEIGHT = 4
_BOLD_WEIGHT = 6
# The glyph beside a script must be this much larger than it.
_SCRIPT_SIZE_RATIO = 0.85
_SUP_RISE = 0.15
_SUB_DROP = 0.08
# How far (in glyphs, either way in text-layer order) a script looks for the
# full-size glyph it sits beside, and how far away (in that glyph's sizes) the
# two may be printed.
_SCRIPT_REACH = 6
_SCRIPT_GAP = 2.5
# Keys are glyph centres rounded to this many decimals of a point.
_KEY_DIGITS = 2
_ASCII_SPACE = tuple(chr(c).isspace() for c in range(128))
_ASCII_ALNUM = tuple(chr(c).isalnum() for c in range(128))


_TextObjectAddress = Callable[[object, int], int | None]
_TEXT_OBJ_ADDR_CACHE: tuple[CFuncPtr, _TextObjectAddress] | None = None


def text_obj_addr_fn(raw_fn: object) -> _TextObjectAddress | None:
    """Return a fast ``CFUNCTYPE(c_void_p, c_void_p, c_int)`` alias for
    ``FPDFText_GetTextObject`` (3x faster than pointer wrap + ``ctypes.cast``),
    or ``None`` when *raw_fn* is mocked or not a real ctypes function pointer.
    """
    global _TEXT_OBJ_ADDR_CACHE
    cache = _TEXT_OBJ_ADDR_CACHE
    if cache is not None and cache[0] is raw_fn:
        return cache[1]
    if not isinstance(raw_fn, CFuncPtr):
        return None
    try:
        addr = ctypes.cast(raw_fn, ctypes.c_void_p).value
    except (TypeError, ctypes.ArgumentError):
        return None
    if not addr:
        return None
    fast = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int)(addr)
    _TEXT_OBJ_ADDR_CACHE = (raw_fn, fast)
    return fast


def _key(x: float, y: float) -> tuple[float, float]:
    return (round(x, _KEY_DIGITS), round(y, _KEY_DIGITS))


def font_name_style(name: str) -> int:
    """Italic and bold bits from a font's name alone."""
    lowered = _BLOCK_SUFFIX_RE.sub("", _SUBSET_PREFIX_RE.sub("", name).lower())
    style = 0
    if _ITALIC_NAME_RE.search(lowered):
        style |= ITALIC
    if _BOLD_NAME_RE.search(lowered):
        style |= BOLD
    return style


def font_weight(name: str, style: int) -> int:
    """A font's weight on a scale from 4 (regular) to 8 (black).

    The name tells apart what a bold flag cannot: journals set "Methods" in a
    bold and "Participants" in a semibold cut of the same family. A font that is
    bold by its flags alone (*style*, see :func:`font_name_style`) counts as 6.
    """
    lowered = _SUBSET_PREFIX_RE.sub("", name).lower()
    named = next((weight for weight, pattern in _WEIGHT_NAMES if pattern.search(lowered)), None)
    if style & BOLD:
        return max(named or 0, _BOLD_WEIGHT)
    return named or _REGULAR_WEIGHT


def dominant_type(
    textpage,
    box: tuple[float, float, float, float],
    boxes: list[tuple[float, float, float, float] | None],
    *,
    among: Sequence[int] | None = None,
    cache: dict[int, tuple[float, int, bool]] | None = None,
) -> tuple[float, int, bool] | None:
    """The type most letters in *box* are set in: size, weight and whether it is upright.

    *box* is left, bottom, right, top in PDF points, *boxes* the tight box of
    every char of the page. The size is the one on the page, the font size times
    the scale of the text matrix: many producers set every font at 1 pt and
    scale it. For the weight see :func:`font_weight`. *among* are the numbers of the
    chars to look at, if not all. *cache* keeps the types of the page's text objects
    between calls. None where the box holds no letter. Never raises.
    """
    try:
        return _dominant_type(textpage, box, boxes, {} if cache is None else cache, among)
    except Exception:  # noqa: BLE001 - the type only refines the level of a heading
        logger.debug("Could not read the type of a text box", exc_info=True)
        return None


def _type_reader(
    textpage, cache: dict[int, tuple[float, int, bool]]
) -> Callable[[int], tuple[float, int, bool]]:
    """A function that gives the type of the char with an index (see dominant_type)."""
    import pypdfium2 as pdfium

    raw = pdfium.raw
    handle = textpage.raw
    name_buf = ctypes.create_string_buffer(256)
    flags = ctypes.c_int(0)
    matrix = raw.FS_MATRIX()

    def char_type(index: int) -> tuple[float, int, bool]:
        address = ctypes.cast(raw.FPDFText_GetTextObject(handle, index), ctypes.c_void_p).value or 0
        known = cache.get(address) if address else None
        if known is not None:
            return known
        flags.value = 0
        length = raw.FPDFText_GetFontInfo(handle, index, name_buf, 256, ctypes.byref(flags))
        name = name_buf.value.decode("latin-1", "replace") if 0 < length <= 256 else ""
        style = font_name_style(name)
        if flags.value & _FLAG_ITALIC:
            style |= ITALIC
        if flags.value & _FLAG_FORCE_BOLD or raw.FPDFText_GetFontWeight(handle, index) >= 600:
            style |= BOLD
        size = float(raw.FPDFText_GetFontSize(handle, index))
        if raw.FPDFText_GetMatrix(handle, index, ctypes.byref(matrix)):
            size *= math.sqrt(abs(matrix.a * matrix.d - matrix.b * matrix.c)) or 1.0
        found = (round(size, 1), font_weight(name, style), not style & ITALIC)
        if address:
            cache[address] = found
        return found

    return char_type


def _dominant_type(
    textpage,
    box: tuple[float, float, float, float],
    boxes: list[tuple[float, float, float, float] | None],
    cache: dict[int, tuple[float, int, bool]],
    among: Sequence[int] | None = None,
) -> tuple[float, int, bool] | None:
    import pypdfium2 as pdfium

    raw = pdfium.raw
    handle = textpage.raw
    left, bottom, right, top = box
    char_type = _type_reader(textpage, cache)
    letters: Counter[tuple[float, int, bool]] = Counter()
    for index in range(len(boxes)) if among is None else among:
        glyph = boxes[index]
        if (
            glyph is None
            or not bottom <= (glyph[1] + glyph[3]) / 2 <= top
            or not left <= (glyph[0] + glyph[2]) / 2 <= right
        ):
            continue
        code = raw.FPDFText_GetUnicode(handle, index)
        if code <= 0x10FFFF and not 0xD800 <= code <= 0xDFFF and chr(code).isalnum():
            letters[char_type(index)] += 1
    return letters.most_common(1)[0][0] if letters else None


class _Glyph(NamedTuple):
    """A printed char: how high its middle is, its tight box, its number on the page."""

    middle: float
    box: tuple[float, float, float, float]
    char: str
    number: int


def _rows(
    textpage,
    box: tuple[float, float, float, float],
    boxes: list[tuple[float, float, float, float] | None],
    size: float,
) -> list[list[_Glyph]]:
    """The glyphs in *box*, line by line from top to bottom, each line from left to right."""
    import pypdfium2 as pdfium

    left, bottom, right, top = box
    glyphs: list[_Glyph] = []
    for index, glyph in enumerate(boxes):
        if (
            glyph is None
            or not bottom <= (glyph[1] + glyph[3]) / 2 <= top
            or not left <= (glyph[0] + glyph[2]) / 2 <= right
        ):
            continue
        code = pdfium.raw.FPDFText_GetUnicode(textpage.raw, index)
        if 32 < code <= 0x10FFFF and not 0xD800 <= code <= 0xDFFF and not chr(code).isspace():
            glyphs.append(_Glyph((glyph[1] + glyph[3]) / 2, glyph, chr(code), index))
    glyphs.sort(reverse=True)
    rows: list[list[_Glyph]] = []
    for item in glyphs:
        if rows and rows[-1][-1].middle - item.middle < 0.35 * size:
            rows[-1].append(item)
        else:
            rows.append([item])
    for row in rows:
        row.sort(key=lambda item: item.box[0])
    return rows


class HeadingLine(NamedTuple):
    """A printed line of a heading: its words, its lower and upper edge, its type."""

    text: str
    bottom: float
    top: float
    type: tuple[float, int, bool]


def heading_lines(
    textpage,
    box: tuple[float, float, float, float],
    boxes: list[tuple[float, float, float, float] | None],
) -> list[HeadingLine]:
    """The printed lines in *box* from top to bottom, for a page that is not turned.

    *box*, *boxes* and the type of a line as in :func:`dominant_type`. Never raises.
    """
    try:
        types: dict[int, tuple[float, int, bool]] = {}
        style = _dominant_type(textpage, box, boxes, types)
        if style is None:
            return []
        char_type = _type_reader(textpage, types)
        lines = []
        for row in _rows(textpage, box, boxes, style[0]):
            letters = Counter(char_type(item.number) for item in row if item.char.isalnum())
            text = row[0].char + "".join(
                item.char if item.number == before.number + 1 else " " + item.char
                for before, item in pairwise(row)
            )
            lines.append(
                HeadingLine(
                    text,
                    min(item.box[1] for item in row),
                    max(item.box[3] for item in row),
                    letters.most_common(1)[0][0] if letters else style,
                )
            )
        return lines
    except Exception:  # noqa: BLE001 - see dominant_type
        logger.debug("Could not read the lines of a heading", exc_info=True)
        return []


# How far pdfium looks for the first letter of a text around the corner of its box, in points.
# Half of it lies on each side.
_FIRST_LETTER_REACH = 32.0


def first_lines(
    textpage,
    box: tuple[float, float, float, float],
    boxes: list[tuple[float, float, float, float] | None],
    char_styles: Mapping[tuple[float, float], int],
) -> tuple[tuple[float, int, bool], float] | None:
    """The type of the first lines of a text, where they are bold or in italics and the next
    one is not, and the height at which they end.

    A short text can lie in one box with its heading ("Funding" and below it "None"). *box*
    and *boxes* as in :func:`dominant_type`, *char_styles* from :func:`page_char_styles`.
    None where the first line holds letters of another face, as one with a run-in heading
    does. For a page that is not turned. Never raises.
    """
    import pypdfium2 as pdfium

    raw, handle = pdfium.raw, textpage.raw
    left, bottom, right, top = box
    reach = _FIRST_LETTER_REACH
    try:
        start = raw.FPDFText_GetCharIndexAtPos(handle, left, top, reach, reach)
        if start < 0 or (glyph := boxes[start]) is None:
            return None

        def face(glyph: tuple[float, float, float, float]) -> int:
            middle = _key((glyph[0] + glyph[2]) / 2, (glyph[1] + glyph[3]) / 2)
            return char_styles.get(middle, 0) & (BOLD | ITALIC)

        if not (first := face(glyph)):
            return None
        style = _type_reader(textpage, {})(start)
        height, end = (glyph[1] + glyph[3]) / 2, glyph[1]
        for index, glyph in enumerate(boxes[start:], start):
            code = raw.FPDFText_GetUnicode(handle, index)
            if glyph is None or code > 0x10FFFF or not chr(code).isalnum():
                continue
            middle = (glyph[1] + glyph[3]) / 2
            if not (bottom <= middle <= top and left <= (glyph[0] + glyph[2]) / 2 <= right):
                break
            is_below = height - middle > 0.5 * style[0]
            if face(glyph) != first:
                return (style, (end + glyph[3]) / 2) if is_below else None
            if is_below:
                height = middle
            end = min(end, glyph[1])
    except Exception:  # noqa: BLE001 - see dominant_type
        logger.debug("Could not read the first lines of a text", exc_info=True)
    return None


# A line in the middle of a column leaves the same gap on both sides, up to this
# share of the column: a paragraph indent in front of the line moves it by half
# of the indent, and unjustified text ends short of the margin.
_CENTRED_DIFFERENCE = 0.1
# A smaller gap (in points) is the rim of a layout region.
_REGION_RIM = 14.0


def is_centred(
    textpage,
    box: tuple[float, float, float, float],
    boxes: list[tuple[float, float, float, float] | None],
    texts: Iterable[tuple[float, float, float, float]],
    size: float,
) -> bool | None:
    """Whether the heading in *box* is printed in the middle of its column.

    *box* and *boxes* as in :func:`dominant_type`, *texts* the boxes of the text
    on the page, *size* the size of the heading. The column is that of the nearest
    text below the heading, or above it where nothing follows. None where the
    heading fills its lines, which does not tell. False where the page has no text
    of two lines beside it. Never raises.
    """
    try:
        lines = _printed_lines(textpage, box, boxes, size)
        if not lines:
            return False
        middle = (min(start for start, _ in lines) + max(end for _, end in lines)) / 2
        column = _text_column(middle, (box[1] + box[3]) / 2, texts, size)
        return column is not None and _stands_in_the_middle(lines, *column)
    except Exception:  # noqa: BLE001 - see dominant_type
        logger.debug("Could not read where a heading stands", exc_info=True)
        return False


def _text_column(
    middle: float,
    height: float,
    texts: Iterable[tuple[float, float, float, float]],
    size: float,
) -> tuple[float, float] | None:
    """The left and the right edge of the text that belongs to a heading.

    *middle* and *height* say where the heading stands, *size* how large it is.
    """
    # A single line can end anywhere.
    beside = [t for t in texts if t[0] <= middle <= t[2] and t[3] - t[1] >= 1.5 * size]
    own = max((t for t in beside if t[3] <= height), key=lambda t: t[3], default=None) or min(
        (t for t in beside if t[1] >= height), key=lambda t: t[1], default=None
    )
    if own is None:
        return None
    # The lines of one paragraph can all end short of the margin. A text that is much
    # wider runs over two columns.
    return own[0], max(t[2] for t in beside if t[2] <= own[2] + 60)


def _printed_lines(
    textpage,
    box: tuple[float, float, float, float],
    boxes: list[tuple[float, float, float, float] | None],
    size: float,
) -> list[tuple[float, float]]:
    """Where each line in *box* starts and ends, without a line number in the margin."""
    lines: list[tuple[float, float]] = []
    for row in _rows(textpage, box, boxes, size):
        pieces = [[row[0]]]
        for item in row[1:]:
            if item.box[0] - pieces[-1][-1].box[2] > 2 * size:
                pieces.append([item])
            else:
                pieces[-1].append(item)
        piece = max(pieces, key=lambda items: sum(item.char.isalpha() for item in items))
        if any(item.char.isalpha() for item in piece):
            lines.append((piece[0].box[0], max(item.box[2] for item in piece)))
    return lines


def _stands_in_the_middle(
    lines: list[tuple[float, float]], left: float, right: float
) -> bool | None:
    gaps = [(start - left, right - end) for start, end in lines]
    if any(abs(a - b) > _CENTRED_DIFFERENCE * (right - left) for a, b in gaps):
        return False
    return True if max(min(gap) for gap in gaps) >= _REGION_RIM else None


def page_char_styles(
    textpage,
    *,
    codes: list[int] | None = None,
    boxes: list[tuple[float, float, float, float] | None] | None = None,
    parent_scales: dict[int, float] | None = None,
) -> dict[tuple[float, float], int]:
    """Style bits of every styled glyph on the page, by the centre of its tight box.

    Unstyled glyphs and whitespace are left out, so a page set in one roman
    font gives an empty dict. *codes* and *boxes*, the pdfium code and tight
    box of every char when the caller already read them (the char records'
    ``raw_out``), save reading them again. *parent_scales*, when provided, maps
    each Form-XObject-nested text object's pointer address to the linear scale
    factor ``sqrt(|det(M)|)`` of its enclosing form matrices. Never raises: a
    page pdfium cannot describe gives an empty dict.
    """
    try:
        return _page_char_styles(textpage, codes, boxes, parent_scales)
    except Exception:  # noqa: BLE001 - formatting is optional; the text stands without it
        logger.debug("Could not read inline formatting from the text layer", exc_info=True)
        return {}


def _page_char_styles(
    textpage,
    codes: list[int] | None,
    boxes: list[tuple[float, float, float, float] | None] | None,
    parent_scales: dict[int, float] | None = None,
) -> dict[tuple[float, float], int]:
    import pypdfium2 as pdfium

    raw = pdfium.raw
    handle = textpage.raw
    n_chars = textpage.count_chars()
    if n_chars <= 0:
        return {}
    left = ctypes.c_double()
    right = ctypes.c_double()
    bottom = ctypes.c_double()
    top = ctypes.c_double()
    ox = ctypes.c_double()
    oy = ctypes.c_double()
    left_ref = ctypes.byref(left)
    right_ref = ctypes.byref(right)
    bottom_ref = ctypes.byref(bottom)
    top_ref = ctypes.byref(top)
    ox_ref = ctypes.byref(ox)
    oy_ref = ctypes.byref(oy)
    name_buf = ctypes.create_string_buffer(256)
    font_styles: dict[int, int] = {}
    # Each FPDF_PAGEOBJECT (text object) shares one font and one rendered size.
    object_info: dict[int, tuple[int, float]] = {}

    def font_style(font) -> int:
        address = ctypes.cast(font, ctypes.c_void_p).value or 0
        cached = font_styles.get(address)
        if cached is not None:
            return cached
        style = 0
        length = raw.FPDFFont_GetBaseFontName(font, name_buf, len(name_buf))
        if 0 < length <= len(name_buf):
            style |= font_name_style(name_buf.value.decode("latin-1", "replace"))
        flags = raw.FPDFFont_GetFlags(font)
        if flags > 0:
            if flags & _FLAG_ITALIC:
                style |= ITALIC
            if flags & _FLAG_FORCE_BOLD:
                style |= BOLD
        if raw.FPDFFont_GetWeight(font) >= 600:
            style |= BOLD
        angle = ctypes.c_int(0)
        if raw.FPDFFont_GetItalicAngle(font, ctypes.byref(angle)) and angle.value != 0:
            style |= ITALIC
        font_styles[address] = style
        return style

    # (cx, cy, style, font size, pdfium index, right edge, alphanumeric)
    # per printed glyph. Rounding into the dict key is deferred to styled glyphs.
    glyphs: list[tuple[float, float, int, float, int, float, bool]] = []
    if codes is not None and len(codes) != n_chars:
        codes = None
    if boxes is not None and len(boxes) != n_chars:
        boxes = None
    c_void_p = ctypes.c_void_p
    cast = ctypes.cast
    get_unicode = raw.FPDFText_GetUnicode
    get_char_box = raw.FPDFText_GetCharBox

    get_text_obj = raw.FPDFText_GetTextObject
    get_text_obj_addr = (
        text_obj_addr_fn(get_text_obj) if isinstance(textpage, pdfium.PdfTextPage) else None
    )
    object_ids = None
    if get_text_obj_addr is not None and _pdfium_bulk.reader is not None:
        object_ids = _pdfium_bulk.reader.object_ids(textpage, n_chars)
    get_font_size = raw.FPDFText_GetFontSize
    get_obj_font = raw.FPDFTextObj_GetFont
    get_obj_matrix = getattr(raw, "FPDFPageObj_GetMatrix", None)
    mat_cls = getattr(raw, "FS_MATRIX", None)
    mat = mat_cls() if (get_obj_matrix is not None and mat_cls is not None) else None
    mat_ref = ctypes.byref(mat) if mat is not None else None
    sqrt = math.sqrt
    glyphs_append = glyphs.append
    obj_get = object_info.get
    ascii_space = _ASCII_SPACE
    ascii_alnum = _ASCII_ALNUM
    any_font_style = 0
    first_size: float | None = None
    any_size_change = False

    def _effective_size(raw_size: float, obj, address: int) -> float:
        size_eff = raw_size
        if obj and mat is not None and get_obj_matrix is not None and get_obj_matrix(obj, mat_ref):
            det = abs(mat.a * mat.d - mat.b * mat.c)
            if det > 1e-6:
                size_eff *= sqrt(det)
        if parent_scales and address:
            pscale = parent_scales.get(address)
            if pscale is not None and pscale > 1e-3:
                size_eff *= pscale
        return size_eff

    for i in range(n_chars):
        code = codes[i] if codes is not None else get_unicode(handle, i)
        if code < 128:
            if code == 0 or ascii_space[code]:
                continue
            alnum = ascii_alnum[code]
        else:
            if code > 0x10FFFF or 0xD800 <= code <= 0xDFFF:
                continue
            ch = chr(code)
            if ch.isspace():
                continue
            alnum = ch.isalnum()
        if boxes is not None:
            box = boxes[i]
            if box is None:
                continue
            box_left, box_bottom, box_right, box_top = box
        elif get_char_box(handle, i, left_ref, right_ref, bottom_ref, top_ref):
            box_left, box_bottom, box_right, box_top = (
                left.value,
                bottom.value,
                right.value,
                top.value,
            )
        else:
            continue
        style = 0
        size = 0.0
        if get_text_obj_addr is not None:
            address = object_ids[i] if object_ids is not None else get_text_obj_addr(handle, i) or 0
            if address:
                cached_obj = obj_get(address)
                if cached_obj is None:
                    obj = get_text_obj(handle, i)
                    font = get_obj_font(obj) if obj else None
                    obj_style = font_style(font) if font else 0
                    obj_size = _effective_size(float(get_font_size(handle, i)), obj, address)
                    cached_obj = object_info[address] = (obj_style, obj_size)
                style, size = cached_obj
            else:
                size = float(get_font_size(handle, i))
        else:
            obj = get_text_obj(handle, i)
            if obj:
                address = cast(obj, c_void_p).value or 0
                cached_obj = obj_get(address)
                if cached_obj is None:
                    font = get_obj_font(obj)
                    obj_style = font_style(font) if font else 0
                    obj_size = _effective_size(float(get_font_size(handle, i)), obj, address)
                    cached_obj = object_info[address] = (obj_style, obj_size)
                style, size = cached_obj
            else:
                size = float(get_font_size(handle, i))
        any_font_style |= style
        if first_size is None:
            first_size = size
        elif size != first_size:
            any_size_change = True
        glyphs_append(
            (
                (box_left + box_right) * 0.5,
                (box_bottom + box_top) * 0.5,
                style,
                size,
                i,
                box_right,
                alnum,
            )
        )

    if not any_font_style and not any_size_change:
        return {}
    if not any_size_change:
        return {_key(cx, cy): style for cx, cy, style, _s, _i, _r, _a in glyphs if style}

    # Baselines are read only for the glyphs a script test needs: only glyphs
    # within ±_SCRIPT_REACH of a font-size change can have a different-sized
    # neighbor, so uniform-size runs skip _script_style completely (bit-exact).
    n_glyphs = len(glyphs)
    origins: dict[int, tuple[float, float]] = {}

    def origin(index: int) -> tuple[float, float]:
        found = origins.get(index)
        if found is None:
            raw.FPDFText_GetCharOrigin(handle, index, ox_ref, oy_ref)
            found = origins[index] = (ox.value, oy.value)
        return found

    near_size_change = bytearray(n_glyphs)
    prev_size = glyphs[0][3] if n_glyphs else 0.0
    for idx in range(1, n_glyphs):
        cur_size = glyphs[idx][3]
        if cur_size != prev_size:
            lo = idx - _SCRIPT_REACH
            if lo < 0:
                lo = 0
            hi = idx + _SCRIPT_REACH
            if hi > n_glyphs:
                hi = n_glyphs
            near_size_change[lo:hi] = b"\x01" * (hi - lo)
            prev_size = cur_size

    angles: dict[int, float] = {}

    def angle_of(index: int) -> float:
        found = angles.get(index)
        if found is None:
            found = angles[index] = float(raw.FPDFText_GetCharAngle(handle, index))
        return found

    out: dict[tuple[float, float], int] = {}
    for index, (cx, cy, style, _size, _char, _right, _alnum) in enumerate(glyphs):
        if near_size_change[index]:
            style |= _script_style(glyphs, index, origin, angle_of)
        if style:
            out[_key(cx, cy)] = style
    return out


def _script_style(glyphs, index: int, origin, angle_of=None) -> int:
    """SUP or SUB when the glyph at *index* is a script beside a full-size glyph, else 0.

    A glyph is compared with the nearest glyph of another size within
    :data:`_SCRIPT_REACH` glyphs, before it and then after it, skipping
    glyphs of its own size (the rest of a script run such as "12") and
    punctuation. Projects onto each host glyph's baseline and perpendicular
    axis so rotated/landscape pages classify scripts accurately.
    """
    size = glyphs[index][3]
    if size <= 0:
        return 0
    for step in (-1, 1):
        for k in range(1, _SCRIPT_REACH + 1):
            j = index + step * k
            if j < 0 or j >= len(glyphs):
                break
            size_j = glyphs[j][3]
            if size_j <= 0 or abs(size - size_j) <= 0.05 * size:
                continue
            if size > _SCRIPT_SIZE_RATIO * size_j:
                # A smaller glyph beside this one, or one barely larger: this
                # glyph is no script of it.
                break
            if not glyphs[j][6]:
                continue
            x, y = origin(glyphs[index][4])
            x_j, y_j = origin(glyphs[j][4])
            reach = _SCRIPT_GAP * size_j
            angle = angle_of(glyphs[j][4]) if angle_of is not None else 0.0
            if abs(angle) < 1e-3:
                right_j = glyphs[j][5]
                if step < 0:
                    near = -0.5 * size_j <= x - right_j <= reach
                else:
                    near = -0.5 * size_j <= x_j - x <= reach + size
                rise = y - y_j
            else:
                ca = math.cos(angle)
                sa = math.sin(angle)
                dx = x - x_j
                dy = y - y_j
                along = dx * ca + dy * sa
                rise = -dx * sa + dy * ca
                if step < 0:
                    near = -0.5 * size_j <= along <= size_j + reach
                else:
                    near = -0.5 * size_j <= -along <= reach + size
            if not near or abs(rise) > size_j:
                break
            if rise >= _SUP_RISE * size_j:
                return SUP
            if rise <= -_SUB_DROP * size_j:
                return SUB
            return 0
    return 0


_SUP_TEN_EXPONENT_RE = re.compile(r"(?<!\d)10([⁺⁻][⁰¹²³⁴⁵⁶⁷⁸⁹]+)")


def _sup_ten_strip_positions(chars: Sequence[str]) -> frozenset[int]:
    """Return character indices inside complete ``10[⁺⁻][⁰¹²³⁴⁵⁶⁷⁸⁹]+`` exponent runs.

    Only complete scientific exponents have redundant ``<sup>`` stripped; bare
    signs (``10⁺``, ``10⁻n``) and raised Unicode byline/title marks (``Ann Lee¹``)
    retain their ``<sup>`` tag.
    """
    if not chars:
        return frozenset()
    text = "".join(chars)
    if "⁺" not in text and "⁻" not in text:
        return frozenset()
    if len(text) == len(chars):
        positions: set[int] = set()
        for match in _SUP_TEN_EXPONENT_RE.finditer(text):
            positions.update(range(match.start(1), match.end(1)))
        return frozenset(positions)
    # Multi-codepoint records (rare): map string offsets back to item indices.
    idx_of: list[int] = []
    for item_idx, ch in enumerate(chars):
        idx_of.extend([item_idx] * len(ch))
    positions = set()
    for match in _SUP_TEN_EXPONENT_RE.finditer(text):
        for off in range(match.start(1), match.end(1)):
            positions.add(idx_of[off])
    return frozenset(positions)


def styled_text_in_box(
    records: Iterable[tuple[str, float, float, bool]],
    styles: dict[tuple[float, float], int],
    left: float,
    bottom: float,
    right: float,
    top: float,
    others: Sequence[tuple[float, float, float, float]] = (),
) -> str | None:
    """The styled source of the region ``[left, right] x [bottom, top]`` (PDF
    points), with the characters that an extraction reads there (see
    ``_reconstruct_text_from_records``); None when none of them is styled.
    *others* are the text boxes of the page."""
    if not styles:
        return None
    from bibr.ocr.native_text import _LINE_MAX_SPREAD, _begins_a_line, _lines_of_box

    # Rounding tolerance for _KEY_DIGITS = 2 is at most 0.005; pad by 0.05 so
    # no boundary glyph rounded into/out of the box can be missed. A line that
    # the edge cuts can stand out by its own height, and go on beside the box.
    # Regions with zero styled glyphs short-circuit immediately.
    pad = 0.05
    b_pad, t_pad = bottom - _LINE_MAX_SPREAD - pad, top + _LINE_MAX_SPREAD + pad
    region_styled_keys = [(sx, sy) for sx, sy in styles if b_pad <= sy <= t_pad]
    if not region_styled_keys:
        return None
    # A PDF record can be empty (a merged accent) or contain several
    # code points. StyledText.add assigns a style to each actual character.
    builder = StyledText()
    pending_break = False
    any_style = False
    get_style = styles.get
    get_line_runs = getattr(records, "_get_line_runs", None)
    if callable(get_line_runs):
        for min_x, max_x, min_y, max_y, run_text, run_items in get_line_runs():
            if max_x < left or min_x > right or max_y < bottom or min_y > top:
                if builder:
                    pending_break = True
                continue
            full_inside = min_x >= left and max_x <= right and min_y >= bottom and max_y <= top
            rl, rr = min_x - pad, max_x + pad
            rb, rt = min_y - pad, max_y + pad
            run_has_style = any(rl <= sx <= rr and rb <= sy <= rt for sx, sy in region_styled_keys)
            if full_inside and not run_has_style:
                if pending_break:
                    builder.add_char("\n", 0)
                    pending_break = False
                builder.add(run_text)
                if builder:
                    pending_break = True
                continue
            read: Sequence[int] = range(len(run_items))
            if not full_inside:
                read = _lines_of_box(run_items, (left, bottom, right, top), others)
            strip_sup_at = _sup_ten_strip_positions([run_items[k][0] for k in read])
            for item_idx, (k, before) in enumerate(zip(read, [None, *read], strict=False)):
                ch, cx, cy, _ = run_items[k]
                if pending_break or _begins_a_line(run_items, before, k):
                    builder.add_char("\n", 0)
                    pending_break = False
                style = (
                    get_style((round(cx, _KEY_DIGITS), round(cy, _KEY_DIGITS)), 0)
                    if (run_has_style and not ch.isspace())
                    else 0
                )
                if item_idx in strip_sup_at and (style & SUP):
                    style &= ~SUP
                if style:
                    any_style = True
                builder.add(ch, style)
            if builder:
                pending_break = True
    else:
        line_buf: list[tuple[str, float, float]] = []

        def _flush_line() -> None:
            nonlocal pending_break, any_style
            if not line_buf:
                return
            strip_sup_at = _sup_ten_strip_positions([item[0] for item in line_buf])
            for item_idx, (ch, cx, cy) in enumerate(line_buf):
                if pending_break:
                    builder.add_char("\n", 0)
                    pending_break = False
                style = (
                    get_style((round(cx, _KEY_DIGITS), round(cy, _KEY_DIGITS)), 0)
                    if not ch.isspace()
                    else 0
                )
                if item_idx in strip_sup_at and (style & SUP):
                    style &= ~SUP
                if style:
                    any_style = True
                builder.add(ch, style)
            line_buf.clear()

        for ch, cx, cy, is_newline in records:
            if is_newline:
                _flush_line()
                if builder:
                    pending_break = True
                continue
            if left <= cx <= right and bottom <= cy <= top:
                line_buf.append((ch, cx, cy))
        _flush_line()
    if not any_style:
        return None
    return builder.markup()
