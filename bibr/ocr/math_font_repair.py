"""Deterministic font-name-keyed repair for legacy publisher math-font encodings.

Certain academic PDF typesetters (notably Elsevier / Wiley Advent ``AdvP4C4E74``,
``AdvPS586B``, ``AdvP4C4E46`` and Adobe ``MathematicalPi-One`` / ``-Four``) map
standard math operators onto printable Latin-1, ASCII-digit, or low control-code
slots without a Unicode ``ToUnicode`` table. Because those code points are
printable (e.g., ``¼`` for ``=``, ``5`` for ``=``, ``2`` for ``−``, ``ð Þ`` for
``( )``, ``þ`` for ``+``), they pass printability gates and silently corrupt
tables (``n 5 198``), inline statistics (``d 5 0.9``, ``q ¼ 0.05``), and
display formulas.

Repairing strictly by **PDF base font name** (after stripping the 6-letter
subset tag ``ABCDEF+``) fixes prose, inline statistics, tables, and formulas in
one pass without ever altering ordinary text fonts.
"""

from __future__ import annotations

import ctypes
import re
from typing import Any

_SUBSET_PREFIX_RE = re.compile(r"^[A-Z]{6}\+")

# MathematicalPi-One / -Four & Elsevier Advent AdvPS586B operator encoding.
_MATH_PI_MAP: dict[int, int] = {
    0x0031: 0x002B,  # '1' -> '+'
    0x0032: 0x2212,  # '2' -> '−'
    0x0033: 0x00D7,  # '3' -> '×'
    0x0034: 0x00F7,  # '4' -> '÷'
    0x0035: 0x003D,  # '5' -> '='
    0x0036: 0x00B1,  # '6' -> '±'
    0x002C: 0x003C,  # ',' -> '<'
    0x002E: 0x003E,  # '.' -> '>'
}

# Wiley / Elsevier Advent AdvP4C4E74 math symbol font encoding.
_ADVP4C4E74_MAP: dict[int, int] = {
    0x00BC: 0x003D,  # '¼' -> '='
    0x00F0: 0x0028,  # 'ð' -> '('
    0x00DE: 0x0029,  # 'Þ' -> ')'
    0x00FE: 0x002B,  # 'þ' -> '+'
    0x00BD: 0x005B,  # '½' -> '['
    0x0004: 0x005D,  # '\x04' -> ']'
    0x0005: 0x2212,  # '\x05' -> '−'
    0x0008: 0x00B0,  # '\x08' -> '°'
    0x0009: 0x00D7,  # '\t' -> '×'
    0x0066: 0x007B,  # 'f' -> '{'
    0x0067: 0x007D,  # 'g' -> '}'
    0x006A: 0x007C,  # 'j' -> '|'
    0x0030: 0x2032,  # '0' -> '′'
    0x0038: 0x2200,  # '8' -> '∀'
    0x0072: 0x2207,  # 'r' -> '∇'
    0x0079: 0x2020,  # 'y' -> '†'
}

# Wiley / Elsevier Advent AdvP4C4E46 math extension font encoding.
_ADVP4C4E46_MAP: dict[int, int] = {
    0x0050: 0x2211,  # 'P' -> '∑'
    0x0058: 0x2211,  # 'X' -> '∑'
    0x005A: 0x222B,  # 'Z' -> '∫'
    0x0068: 0x005B,  # 'h' -> '['
    0x0069: 0x005D,  # 'i' -> ']'
    0x006E: 0x007B,  # 'n' -> '{'
    0x006F: 0x007D,  # 'o' -> '}'
}

# Oxford / OUP TeX_CM_Maths_Symbols Latin-1 operator slots observed in IJE PDFs.
_TEX_CM_MATHS_SYMBOLS_MAP: dict[int, int] = {
    0x00BC: 0x003D,  # '¼' -> '='
    0x00FE: 0x002B,  # 'þ' -> '+'
    0x00F0: 0x0028,  # 'ð' -> '('
    0x00DE: 0x0029,  # 'Þ' -> ')'
}

LEGACY_MATH_FONT_MAPS: dict[str, dict[int, int]] = {
    "advp4c4e74": _ADVP4C4E74_MAP,
    "advp4c4e46": _ADVP4C4E46_MAP,
    "advps586b": _MATH_PI_MAP,
    "mathematicalpi-one": _MATH_PI_MAP,
    "mathematicalpi-four": _MATH_PI_MAP,
    "mathematicalpi-1": _MATH_PI_MAP,
    "mathematicalpi-4": _MATH_PI_MAP,
    "tex_cm_maths_symbols": _TEX_CM_MATHS_SYMBOLS_MAP,
}

#: Fast membership filter — characters outside this set never trigger a PDFium font lookup.
REPAIRABLE_CODES: frozenset[int] = frozenset(
    code for mapping in LEGACY_MATH_FONT_MAPS.values() for code in mapping
)


def normalize_pdf_font_name(name: str) -> str:
    """Strip a 6-letter PDF subset prefix (``ABCDEF+``) and lowercase."""
    return _SUBSET_PREFIX_RE.sub("", name.strip()).lower()


def font_repair_map(font_name: str) -> dict[int, int] | None:
    """Return the codepoint repair map for *font_name*, or ``None`` if standard."""
    if not font_name:
        return None
    return LEGACY_MATH_FONT_MAPS.get(normalize_pdf_font_name(font_name))


def repair_legacy_math_code(font_name: str, code: int) -> int:
    """Return the repaired Unicode code point for *code* in *font_name*."""
    mapping = font_repair_map(font_name)
    if mapping is None:
        return code
    return mapping.get(code, code)


class PageMathFontRepair:
    """Per-page cached legacy math-font repairer backed by PDFium text objects.

    Caches font lookup by ``FPDF_PAGEOBJECT`` address and ``FPDF_FONT`` address
    so pages without legacy math fonts incur only a single O(1) dict lookup per
    candidate glyph.
    """

    def __init__(self, textpage: Any, *, enabled: bool | None = None) -> None:
        import pypdfium2 as pdfium

        from bibr.ocr.char_styles import text_obj_addr_fn

        if enabled is False:
            self._enabled = False
            return
        self._enabled = isinstance(textpage, pdfium.PdfTextPage)
        if not self._enabled:
            return
        raw = pdfium.raw
        get_text_obj = getattr(raw, "FPDFText_GetTextObject", None)
        get_obj_font = getattr(raw, "FPDFTextObj_GetFont", None)
        get_base_font_name = getattr(raw, "FPDFFont_GetBaseFontName", None)
        if get_text_obj is None or get_obj_font is None or get_base_font_name is None:
            self._enabled = False
            return
        self._handle = textpage.raw
        self._get_text_obj = get_text_obj
        self._get_text_obj_addr = text_obj_addr_fn(get_text_obj)
        self._get_obj_font = get_obj_font
        self._get_base_font_name = get_base_font_name
        self._name_buf = ctypes.create_string_buffer(256)
        self._obj_maps: dict[int, dict[int, int] | None] = {}
        self._font_maps: dict[int, dict[int, int] | None] = {}

    def _font_map(self, font: Any) -> dict[int, int] | None:
        font_addr = ctypes.cast(font, ctypes.c_void_p).value or 0
        if font_addr in self._font_maps:
            return self._font_maps[font_addr]
        length = self._get_base_font_name(font, self._name_buf, len(self._name_buf))
        mapping: dict[int, int] | None = None
        if 0 < length <= len(self._name_buf):
            fname = self._name_buf.value.decode("latin-1", "replace")
            mapping = font_repair_map(fname)
        self._font_maps[font_addr] = mapping
        return mapping

    def repair_at(self, index: int, code: int) -> int:
        """Repair *code* at PDFium char *index* if its font is a known legacy math font."""
        if not self._enabled or code not in REPAIRABLE_CODES:
            return code
        addr = (
            (self._get_text_obj_addr(self._handle, index) or 0)
            if self._get_text_obj_addr is not None
            else 0
        )
        if addr:
            if addr in self._obj_maps:
                mapping = self._obj_maps[addr]
                return mapping.get(code, code) if mapping is not None else code
            obj = self._get_text_obj(self._handle, index)
            font = self._get_obj_font(obj) if obj else None
            mapping = self._font_map(font) if font else None
            self._obj_maps[addr] = mapping
            return mapping.get(code, code) if mapping is not None else code
        obj = self._get_text_obj(self._handle, index)
        if not obj:
            return code
        font = self._get_obj_font(obj)
        if not font:
            return code
        mapping = self._font_map(font)
        return mapping.get(code, code) if mapping is not None else code
