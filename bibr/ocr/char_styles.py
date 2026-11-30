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
import re
from collections.abc import Iterable

from bibr.utils.inline_markup import BOLD, ITALIC, SUB, SUP, StyledText

logger = logging.getLogger(__name__)

_FLAG_ITALIC = 1 << 6
_FLAG_FORCE_BOLD = 1 << 18
# A subset font's name starts with six capitals and a plus ("ABCDEF+Times-Bold").
_SUBSET_PREFIX_RE = re.compile(r"^[A-Z]{6}\+")
_ITALIC_NAME_RE = re.compile(
    r"ital|oblique|slant|kursiv"
    # Adobe "-It", "-BoldIt", "-SemiboldIt"; Advent ".I", ".BI"
    r"|[-_,.](?:[a-z]*)it$|\.b?i$"
    # TeX Computer Modern text, math and slanted italics; Latin Modern "LMRoman10-Italic"
    r"|^(?:cm|eu)(?:ti|mi|bxti|sl|bxsl|ssi|itt|mib)\d"
)
_BOLD_NAME_RE = re.compile(
    r"bold|black|heavy|semibd|demi"
    r"|[-_,.](?:bd|b|bi|medi|mediital)$"
    r"|^cm(?:bx|b|bxti|bxsl|ssbx|mib)\d"
)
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


def _key(x: float, y: float) -> tuple[float, float]:
    return (round(x, _KEY_DIGITS), round(y, _KEY_DIGITS))


def font_name_style(name: str) -> int:
    """Italic and bold bits from a font's name alone."""
    lowered = _SUBSET_PREFIX_RE.sub("", name).lower()
    style = 0
    if _ITALIC_NAME_RE.search(lowered):
        style |= ITALIC
    if _BOLD_NAME_RE.search(lowered):
        style |= BOLD
    return style


def page_char_styles(
    textpage,
    *,
    codes: list[int] | None = None,
    boxes: list[tuple[float, float, float, float] | None] | None = None,
) -> dict[tuple[float, float], int]:
    """Style bits of every styled glyph on the page, by the centre of its tight box.

    Unstyled glyphs and whitespace are left out, so a page set in one roman
    font gives an empty dict. *codes* and *boxes*, the pdfium code and tight
    box of every char when the caller already read them (the char records'
    ``raw_out``), save reading them again. Never raises: a page pdfium cannot
    describe gives an empty dict.
    """
    try:
        return _page_char_styles(textpage, codes, boxes)
    except Exception:  # noqa: BLE001 - formatting is optional; the text stands without it
        logger.debug("Could not read inline formatting from the text layer", exc_info=True)
        return {}


def _page_char_styles(textpage, codes, boxes) -> dict[tuple[float, float], int]:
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
    object_styles: dict[int, int] = {}

    def font_style(font) -> int:
        address = ctypes.cast(font, ctypes.c_void_p).value or 0
        cached = font_styles.get(address)
        if cached is not None:
            return cached
        style = 0
        length = raw.FPDFFont_GetBaseFontName(font, name_buf, len(name_buf))
        if length > 0:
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

    # (centre key, style, font size, pdfium index, right edge, alphanumeric)
    # per printed glyph.
    glyphs: list[tuple[tuple[float, float], int, float, int, float, bool]] = []
    if codes is not None and len(codes) != n_chars:
        codes = None
    if boxes is not None and len(boxes) != n_chars:
        boxes = None
    for i in range(n_chars):
        code = codes[i] if codes is not None else raw.FPDFText_GetUnicode(handle, i)
        if code in (0x0A, 0x0D) or code == 0x20 or code == 0 or code > 0x10FFFF:
            continue
        if 0xD800 <= code <= 0xDFFF:
            continue
        ch = chr(code)
        if ch.isspace():
            continue
        if boxes is not None:
            box = boxes[i]
            if box is None:
                continue
            box_left, box_bottom, box_right, box_top = box
        elif raw.FPDFText_GetCharBox(handle, i, left_ref, right_ref, bottom_ref, top_ref):
            box_left, box_bottom, box_right, box_top = (
                left.value,
                bottom.value,
                right.value,
                top.value,
            )
        else:
            continue
        style = 0
        obj = raw.FPDFText_GetTextObject(handle, i)
        if obj:
            address = ctypes.cast(obj, ctypes.c_void_p).value or 0
            obj_style = object_styles.get(address)
            if obj_style is None:
                font = raw.FPDFTextObj_GetFont(obj)
                obj_style = font_style(font) if font else 0
                object_styles[address] = obj_style
            style = obj_style
        glyphs.append(
            (
                _key((box_left + box_right) / 2.0, (box_bottom + box_top) / 2.0),
                style,
                raw.FPDFText_GetFontSize(handle, i),
                i,
                box_right,
                ch.isalnum(),
            )
        )

    # Baselines are read only for the glyphs a script test needs: most glyphs
    # sit among glyphs of their own size and are never asked.
    origins: dict[int, tuple[float, float]] = {}

    def origin(index: int) -> tuple[float, float]:
        found = origins.get(index)
        if found is None:
            raw.FPDFText_GetCharOrigin(handle, index, ox_ref, oy_ref)
            found = origins[index] = (ox.value, oy.value)
        return found

    out: dict[tuple[float, float], int] = {}
    for index, (key, style, _size, _char, _right, _alnum) in enumerate(glyphs):
        style |= _script_style(glyphs, index, origin)
        if style:
            out[key] = style
    return out


def _script_style(glyphs, index: int, origin) -> int:
    """SUP or SUB when the glyph at *index* is a script beside a full-size glyph, else 0.

    A glyph is compared with the nearest glyph of another size within
    :data:`_SCRIPT_REACH` glyphs, before it and then after it, skipping
    glyphs of its own size (the rest of a script run such as "12") and
    punctuation.
    """
    size = glyphs[index][2]
    if size <= 0:
        return 0
    for step in (-1, 1):
        for k in range(1, _SCRIPT_REACH + 1):
            j = index + step * k
            if j < 0 or j >= len(glyphs):
                break
            size_j = glyphs[j][2]
            if size_j <= 0 or abs(size - size_j) <= 0.05 * size:
                continue
            if size > _SCRIPT_SIZE_RATIO * size_j:
                # A smaller glyph beside this one, or one barely larger: this
                # glyph is no script of it.
                break
            if not glyphs[j][5]:
                continue
            x, y = origin(glyphs[index][3])
            x_j, y_j = origin(glyphs[j][3])
            right_j = glyphs[j][4]
            reach = _SCRIPT_GAP * size_j
            if step < 0:
                near = -0.5 * size_j <= x - right_j <= reach
            else:
                near = -0.5 * size_j <= x_j - x <= reach + size
            if not near or abs(y - y_j) > size_j:
                break
            rise = y - y_j
            if rise >= _SUP_RISE * size_j:
                return SUP
            if rise <= -_SUB_DROP * size_j:
                return SUB
            return 0
    return 0


def styled_text_in_box(
    records: Iterable[tuple[str, float, float, bool]],
    styles: dict[tuple[float, float], int],
    left: float,
    bottom: float,
    right: float,
    top: float,
) -> str | None:
    """The styled source of the region ``[left, right] x [bottom, top]`` (PDF
    points), read from the page's char records by centre containment; None
    when no glyph in it is styled."""
    if not styles:
        return None
    builder = StyledText()
    pending_break = False
    any_style = False
    for ch, cx, cy, is_newline in records:
        if is_newline:
            if builder:
                pending_break = True
            continue
        if left <= cx <= right and bottom <= cy <= top:
            if pending_break:
                builder.add("\n")
                pending_break = False
            style = styles.get(_key(cx, cy), 0) if not ch.isspace() else 0
            any_style = any_style or bool(style)
            builder.add(ch, style)
    if not any_style:
        return None
    return builder.markup()
