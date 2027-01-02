"""Repair for publisher math fonts that give PDFium no usable character.

The first two kinds of font below are recognised by their **PDF base font name**
(without the 6-letter subset tag ``ABCDEF+``), so ordinary text fonts are never altered.

**Signs on printable codes.** Certain academic PDF typesetters (notably Elsevier /
Wiley Advent ``AdvP4C4E74``, ``AdvPS586B``, ``AdvP4C4E46`` and Adobe
``MathematicalPi-One`` / ``-Four``) map standard math operators onto printable
Latin-1 or ASCII-digit slots without a Unicode ``ToUnicode`` table. Because those
code points are printable (e.g., ``¼`` for ``=``, ``5`` for ``=``, ``2`` for ``−``,
``ð Þ`` for ``( )``, ``þ`` for ``+``), they pass printability gates and silently
corrupt tables (``n 5 198``), inline statistics (``d 5 0.9``, ``q ¼ 0.05``), and
display formulas. A fixed map per font repairs them (:data:`LEGACY_MATH_FONT_MAPS`).
In older PLOS fonts an explicit character can itself look like a bare code:
applying the map to a correctly decoded ``=`` would yield ``∇``.
Adobe's Symbol font has a Greek letter or a sign on every code, and some PDFs report
only the code: ``a = .025`` for ``α = .025``, or nothing readable for the η in
``ηp² = .47``, which then looked like ``p = .47``.

**Numbered glyphs.** The Mathematical Pi fonts of APA's journals call their
glyphs ``H11005`` (``=``) or ``H11021`` (``<``), and Advent's TeX fonts call theirs
``C0`` (``−``). Each PDF hands out codes from 1 or 2 upwards in the order of first
use, so one code is ``=`` in this article and ``−`` in the next, and PDFium can only
report the bare code. Code 2 is also how PDFium marks a line-end hyphen, so
``p < .001`` was read as ``p .001`` and ``Z = −2.10`` as ``Z = 2.10`` without a
trace. The PDF's own list of glyph names says which sign each code stands for
(:func:`_document_signs`).

**Points called colons.** In TeX's italic font the decimal point has the place of ":",
and the comma that of ";". Where a PDF keeps only the place, ``p > 0.05`` is read as
``p > 0:05``, also from fonts whose name says nothing. The shape does: a colon is more
than half as high as the digit behind it, a point or a comma is not
(:func:`_points_called_colons`).

Prose, inline statistics, tables, and formulas are repaired in one pass.
"""

from __future__ import annotations

import ctypes
import io
import logging
import math
import re
import weakref
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

# The tag of a subset ("ABCDEF+"). A font that was subset twice has two, and PDFium takes off one.
_SUBSET_PREFIX_RE = re.compile(r"^(?:[A-Z]{6}\+\s*)+")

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
# The other codes of MathematicalPi-One, from the table that Rockefeller's journals keep
# with it. Its capitals that look like Latin ones stand there as Latin letters.
_MATH_PI_ONE_MAP: dict[int, int] = {
    **_MATH_PI_MAP,
    **dict(
        zip(
            map(ord, "#$%-0789=?CDFGJLPQRSVWYabcdefghijklmnopqrstuvwxyz"),
            map(ord, "≤≥≦‴″∓°′∇·ΨΔΦΓΞΛΠΘPΣΩϐΥαβψδϵϕγηιξκλμνοπϑρστθωφχυζ"),
            strict=True,
        )
    ),
}

# Wiley / Elsevier Advent AdvP4C4E74 math symbol font encoding.
_ADVP4C4E74_MAP: dict[int, int] = {
    0x00BC: 0x003D,  # '¼' -> '='
    0x00F0: 0x0028,  # 'ð' -> '('
    0x00DE: 0x0029,  # 'Þ' -> ')'
    0x00FE: 0x002B,  # 'þ' -> '+'
    0x00BD: 0x005B,  # '½' -> '['
    0x0066: 0x007B,  # 'f' -> '{'
    0x0067: 0x007D,  # 'g' -> '}'
    0x006A: 0x007C,  # 'j' -> '|'
    0x0030: 0x2032,  # '0' -> '′'
    0x0038: 0x2200,  # '8' -> '∀'
    0x0072: 0x2207,  # 'r' -> '∇'
    0x0079: 0x2020,  # 'y' -> '†'
    0xE001: 0x2212,  # a private code -> '−'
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

# TeX's roman font has accents where ASCII has other signs: "H€allberg" is Hällberg and
# "Fraz~ao" Frazão. Its "ˆ" can be a "^" that the author typed ("R^2"), so that one stays.
_TEX_ROMAN_MAP: dict[int, int] = {
    0x005F: 0x02D9,  # '_' -> '˙'
    0x007E: 0x02DC,  # '~' -> '˜'
    0x20AC: 0x00A8,  # '€' -> '¨'
}

# Oxford / OUP TeX_CM_Maths_Symbols Latin-1 operator slots observed in IJE PDFs.
_TEX_CM_MATHS_SYMBOLS_MAP: dict[int, int] = {
    0x0000: 0x2212,  # the first place -> '−'
    0x00BC: 0x003D,  # '¼' -> '='
    0x00FE: 0x002B,  # 'þ' -> '+'
    0x00F0: 0x0028,  # 'ð' -> '('
    0x00DE: 0x0029,  # 'Þ' -> ')'
    0x0021: 0x2192,  # '!' -> '→'
}

# TeX's italic letters. In its encoding these three codes are other signs, and the font
# has no "=", ":" or ";": "mmol=l" is printed "mmol/l", and "0:07" is 0.07.
_TEX_ITALIC_MAP: dict[int, int] = {
    0x003A: 0x002E,  # ':' -> '.'
    0x003B: 0x002C,  # ';' -> ','
    0x003D: 0x002F,  # '=' -> '/'
}

# What stands in the places of TeX's fonts, from the right tables that Wiley's PDFs have. A
# place that is not listed has the character of ASCII, or a script letter instead of it.
TEX_SYMBOLS = "−·×∗÷⋄±∓⊕⊖⊗⊘⊙◯°•≍≡⊆⊇≤≥⪯⪰∼≈⊂⊃≪≫≺≻"
TEX_PLACES: dict[str, dict[int, str]] = {
    "roman": {
        **dict(enumerate("ΓΔΘΛΞΠΣΥΦΨΩﬀﬁﬂﬃﬄıȷ`´ˇ˘¯˚¸ßæœøÆŒØ\u0337")),
        **dict(zip(map(ord, "\"'<>\\^_`{|}~\x7f"), "”’¡¿“ˆ˙‘–—˝˜¨", strict=True)),
    },
    "italic": {
        **dict(enumerate("ΓΔΘΛΞΠΣΥΦΨΩαβγδϵζηθικλμνξπρστυϕχψωεϑϖϱςφ↼↽⇀⇁˓˒▹◃")),
        **dict(zip(map(ord, ":;=?@[\\]^_`{|}~"), ".,/⋆∂♭♮♯⌣⌢ℓıȷ℘\u20d7", strict=True)),
    },
    "symbols": {
        **dict(enumerate(TEX_SYMBOLS + "←→↑↓↔↗↘≃⇐⇒⇑⇓⇔↖↙∝′∞∈∋△▽/↦∀∃¬∅ℜℑ⊤⊥ℵ")),
        **dict(enumerate("∪∩⊎∧∨⊢⊣⌊⌋⌈⌉{}⟨⟩|‖↕⇕\\≀√∐∇∫⊔⊓⊑⊒§†‡¶♣♢♡♠∠≅⋈⊨⇌()+=[]", ord("["))),
    },
}
# Where fonts share a table that does not know a sign, :mod:`bibr.ocr.font_tables` gives it the
# place in the font above this number.
TEX_PLACE = 0xF000


def _by_tex_place(kind: str) -> dict[int, int]:
    return {TEX_PLACE + place: ord(sign) for place, sign in TEX_PLACES[kind].items()}


# APA's journals from 2021 on, read off the printed pages. AdvPSMP13 holds the
# small Greek letters in alphabetical order: nine of them seen, all in place.
_ADVPSMP13_MAP: dict[int, int] = {
    **{ord("a") + n: ord(letter) for n, letter in enumerate("αβγδεζηθικλμνξοπρστυφχψω")},
    0x0044: 0x0394,  # 'D' -> 'Δ'
    0x002F: 0x03D5,  # '/' -> 'ϕ'
}
_ADVP6658_MAP: dict[int, int] = {
    0x006E: 0x25A0,  # 'n' -> '■', the mark that ends an article
}
_ADVP7DED_MAP: dict[int, int] = {
    0x0032: 0x2212,  # '2' -> '−'
}

# PLOS's journals up to 2015 set each sign in a font of its own, and the PDF reports the bare
# code: "467±58" was read as "467658", "P < 0.03" as "P , 0.03" and "10 µg" as "10 mg". The
# codes were compared with the publisher's XML in 1,102 papers, 196 of them from PLOS. Each
# stood for its sign at least five times and in two papers, and never for another one.
# AdvP7DA6 is MathematicalPi-One: 13 of its codes were seen, all in place.
_ADVP3D3256_MAP: dict[int, int] = {
    0x0036: 0x00B1,  # '6' -> '±'
}
_ADVPI1_MAP: dict[int, int] = {
    0x002B: 0x00B1,  # '+' -> '±'
    0x0036: 0x00D7,  # '6' -> '×', not the '±' of MathematicalPi-One
    0x0038: 0x00B0,  # '8' -> '°'
    0x0044: 0x0394,  # 'D' -> 'Δ'
    0x0061: 0x03B1,  # 'a' -> 'α'
    0x0062: 0x03B2,  # 'b' -> 'β'
    0x006D: 0x03BC,  # 'm' -> 'μ'
    0x007B: 0x2020,  # '{' -> '†'
}
_ADVP7DB7_MAP: dict[int, int] = {
    0x002C: 0x223C,  # ',' -> '∼'
    0x003C: 0x2248,  # '<' -> '≈'
}
_ADVP44E6F4_MAP: dict[int, int] = {
    0x0075: 0x00B0,  # 'u' -> '°'
}
_ADVP7CAC_MAP: dict[int, int] = {
    0x0048: 0x00AE,  # 'H' -> '®'
    0x0052: 0x2192,  # 'R' -> '→'
}
_ADVP7CA8_MAP: dict[int, int] = {
    0x004E: 0x2022,  # 'N' -> '•'
}
_ADVP40798_MAP: dict[int, int] = {
    0x0022: 0x00B6,  # '"' -> '¶'
    0x0031: 0x00A7,  # '1' -> '§'
    0x00A1: 0x00B1,  # '¡' -> '±'
}
# Their Greek letters, upright, italic and bold. Not the order of MathematicalPi-One.
_ADVENT_GREEK_MAP: dict[int, int] = dict(
    zip(map(ord, "Dabcdegklmpwxy"), map(ord, "Δαβγδεηκλμπφχψ"), strict=True)
)

# The Royal Society of Chemistry's Greek letters and signs, and one of the Journal of
# Chiropractic Education's: only the codes that were compared with a printed page.
_ADVPS3F4C13_MAP: dict[int, int] = {
    0x006D: 0x00B5,  # 'm' -> 'µ', of units
    0x0061: 0x03B1,  # 'a' -> 'α'
    0x0062: 0x03B2,  # 'b' -> 'β'
    0x0044: 0x0394,  # 'D' -> 'Δ'
}
_ADVPS4721B4_MAP: dict[int, int] = {
    0x0061: 0x03B1,  # 'a' -> 'α'
    0x0062: 0x03B2,  # 'b' -> 'β'
    0x0064: 0x03B4,  # 'd' -> 'δ'
    0x006C: 0x03BB,  # 'l' -> 'λ'
    0x006E: 0x03BD,  # 'n' -> 'ν'
    0x0071: 0x03B8,  # 'q' -> 'θ'
    0x0073: 0x03C3,  # 's' -> 'σ'
    0x0033: 0x03B5,  # '3' -> 'ε'
}
_ADVPS3EA34C_MAP: dict[int, int] = {
    0x0063: 0x02D9,  # 'c' -> '˙', the dot of a radical
}
_ADVPS40C6FB_MAP: dict[int, int] = {
    0x002F: 0x2192,  # '/' -> '→'
}
_ADVPS44A44B_MAP: dict[int, int] = {
    0x0024: 0x00B7,  # '$' -> '·'
    0x005D: 0x003D,  # ']' -> '=', a double bond
}
_ADVOT8817665D_MAP: dict[int, int] = {
    0x0024: 0x2265,  # '$' -> '≥'
}
# One sign each, compared with the text of the publisher.
_ADVTIR_SYMB_MAP: dict[int, int] = {
    0x0039: 0x00D7,  # '9' -> '×'
}
_ESSTIX_NINE_MAP: dict[int, int] = {
    0x0065: 0x03B5,  # 'e' -> 'ε'
}
_GREEK_MEDIUM_MAP: dict[int, int] = {
    0x006B: 0x03BA,  # 'k' -> 'κ'
}
# The tick and the cross in tables, as the bare code or as Windows reports it.
_WINGDINGS_MAP: dict[int, int] = {
    0x00FB: 0x2717,  # 'û' -> '✗'
    0x00FC: 0x2713,  # 'ü' -> '✓'
    0xF0FB: 0x2717,
    0xF0FC: 0x2713,
}
# A font of icons whose table gives the unknown character for the logo of ORCID. As a
# private code it is left out like any other icon.
_ACADEMICONS_MAP: dict[int, int] = {0xFFFD: 0xE840}

# Adobe's Symbol font (0x20 to 0xFE, see SYMBOL.TXT at unicode.org) and those made like it.
# "SymbolStd-Medium" is another one, with Latin letters: ITC Symbol.
_SYMBOL_FONT_RE = re.compile(r"symbol(?:mt|std)?(?:,.*)?|euclidsymbol(?:[,-].*)?|standardsym.*")
_SYMBOLS: dict[int, str] = dict(
    zip(
        (*range(0x21, 0x7F), *range(0xA1, 0xF0), *range(0xF1, 0xFF)),
        "!∀#∃%&∋()∗+,−./0123456789:;<=>?≅ΑΒΧΔΕΦΓΗΙϑΚΛΜΝΟΠΘΡΣΤΥςΩΞΨΖ[∴]⊥_‾αβχδεφγηιϕκλμνοπθρστυϖωξψζ{|}∼"
        "ϒ′≤⁄∞ƒ♣♦♥♠↔←↑→↓°±″≥×∝∂•÷≠≡≈…|⎯↵ℵℑℜ℘⊗⊕∅∩∪⊃⊇⊄⊂⊆∈∉∠∇®©™∏√⋅¬∧∨⇔⇐⇑⇒⇓◊〈®©™∑⎛⎜⎝⎡⎢⎣⎧⎨⎩⎪"
        "〉∫⌠⎮⌡⎞⎟⎠⎤⎥⎦⎫⎬⎭",
        strict=True,
    )
)
# A PDF reports the character, or the code with 0xF000 added, as Windows does, or the bare
# code. That is certain for a letter or another character that is not in the font.
_BARE_SYMBOLS = {
    code
    for code in _SYMBOLS
    if (code > 0xA0 or chr(code).isalpha()) and chr(code) not in {*_SYMBOLS.values(), *"·µ\xad"}
}
_SYMBOL_MAP: dict[int, int] = {
    **{0xF000 + code: ord(sign) for code, sign in _SYMBOLS.items()},
    **{code: ord(_SYMBOLS[code]) for code in _BARE_SYMBOLS},
}

_PLOS_MAPS = {
    "advp3d3256": _ADVP3D3256_MAP,
    "advp3eaa99": _ADVENT_GREEK_MAP,
    "advp40798": _ADVP40798_MAP,
    "advp43a417": _ADVENT_GREEK_MAP,
    "advp43b38b": _ADVENT_GREEK_MAP,
    "advp44e6f4": _ADVP44E6F4_MAP,
    "advp697c": _SYMBOL_MAP,
    "advp7ca8": _ADVP7CA8_MAP,
    "advp7cac": _ADVP7CAC_MAP,
    "advp7da6": _MATH_PI_ONE_MAP,
    "advp7db7": _ADVP7DB7_MAP,
    "advpi1": _ADVPI1_MAP,
}

LEGACY_MATH_FONT_MAPS: dict[str, dict[int, int]] = {
    **_PLOS_MAPS,
    "academicons": _ACADEMICONS_MAP,
    "advmacmthsyn": _ADVP4C4E74_MAP,
    # Frontiers' Symbol font, italic and upright: thirteen letters were compared.
    "advot2f02755f.i": _SYMBOL_MAP,
    "advot3f84ef53": _SYMBOL_MAP,
    "advot463cc31e": _MATH_PI_MAP,
    "advot8817665d": _ADVOT8817665D_MAP,
    "advp4c4e74": _ADVP4C4E74_MAP,
    "advp4c4e46": _ADVP4C4E46_MAP,
    "advp4c4e51": _TEX_ITALIC_MAP,
    "advp4c4e59": _TEX_ROMAN_MAP,
    "advp6658": _ADVP6658_MAP,
    "advp7ded": _ADVP7DED_MAP,
    "advp80675": _MATH_PI_MAP,
    "advps3ea34c": _ADVPS3EA34C_MAP,
    "advps3f4c13": _ADVPS3F4C13_MAP,
    "advps40c6fb": _ADVPS40C6FB_MAP,
    "advps44a44b": _ADVPS44A44B_MAP,
    "advps4721b4": _ADVPS4721B4_MAP,
    "advps586b": _MATH_PI_MAP,
    "advpsmp13": _ADVPSMP13_MAP,
    "advpsunvgmp": _MATH_PI_MAP,
    "advtir_symb": _ADVTIR_SYMB_MAP,
    "esstix-nine": _ESSTIX_NINE_MAP,
    "greek_medium": _GREEK_MEDIUM_MAP,
    "macmthsyn": _ADVP4C4E74_MAP,
    "mathematicalpi-one": _MATH_PI_ONE_MAP,
    "mathematicalpi-four": _MATH_PI_MAP,
    "mathematicalpi-1": _MATH_PI_ONE_MAP,
    "mathematicalpi-4": _MATH_PI_MAP,
    "tex_cm_bold_maths_symbols": {**_TEX_CM_MATHS_SYMBOLS_MAP, **_by_tex_place("symbols")},
    "tex_cm_maths_italic": {**_TEX_ITALIC_MAP, **_by_tex_place("italic")},
    "tex_cm_maths_symbols": {**_TEX_CM_MATHS_SYMBOLS_MAP, **_by_tex_place("symbols")},
    "tex_cm_roman": {**_TEX_ROMAN_MAP, **_by_tex_place("roman")},
    "wingdings": _WINGDINGS_MAP,
    "wingdings-regular": _WINGDINGS_MAP,
}

# The ring that TeX's authors raise for a degree sign: "90◦", "30 ◦C". Right behind a digit or
# before the C it stands for nothing else. Elsewhere it is an operator: "x1 ◦ x2".
_RINGS = (0x25E6, 0x2218)
_RING_FONT_RE = re.compile(r"cm_(?:bold_)?maths|cmsy|mtsy|math")
_RING_MAP: dict[int, int] = dict.fromkeys(_RINGS, 0x00B0)


def _pairs(table: str) -> dict[str, str]:
    """``{glyph name: sign}`` from a table of names, each followed by its sign."""
    words = table.split()
    return dict(zip(words[::2], words[1::2], strict=True))


# The Mathematical Pi fonts, compared with the printed pages of APA's journals.
# Greek runs in alphabetical order: 11 capitals and 20 small letters were seen,
# all in place, and the rest follow from it. A leading "HS" is a slashed sign.
_PI_SIGNS: dict[str, str] = {
    **{f"H{9001 + n}": letter for n, letter in enumerate("ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ")},
    **{f"H{9251 + n}": letter for n, letter in enumerate("αβγδεζηθικλμνξοπρσςτυφχψω")},
    **_pairs(
        """
        H9277 ϑ   H9278 ϕ   H9280 ϵ   H5112 ℒ   H5113 ℳ   H6126 ¯
        H11001 +  H11002 −  H11003 ×  H11004 ÷  H11005 =  HS11005 ≠  H11006 ±
        H11009 ∞  H11011 ∼  H11013 ≡  H11015 ≈  H11017 ≦  H11021 <   H11022 >
        H11028 ∠  H11032 ′  H11033 ″  H11061 ≅  H11084 ≧  H11128 ∂   H11341 |
        H11349 ≤  H11350 ≥  H11364 ⊻  H11408 /  H11470 ≙
        H11545 +  H11546 −  H11547 ×  H11549 =  H11569 *
        H14067 ‖  H18546 ■  H20038 ♀  H20040 ♂  H20666 ⊂  H20678 ∈
        H20844 √  H20848 ∫  H20857 √  H20858 ∑  H20863 ∏  H20913 ∑   H33370 ∩
        H20849 (  H20850 )  H20851 [  H20852 ]  H20853 {  H20854 }
        H20855 ⟨  H20856 ⟩  H20873 (  H20874 )  H20875 [  H20876 ]
        H20877 {  H20878 }  H20900 [  H20901 ]  H20902 {
        """
    ),
}
_PI_FONT_RE = re.compile(r"(?:math|comm)[\w -]*pi")

# Advent names the glyphs of its TeX fonts by their place in TeX's own encodings:
# the symbol font (OMS) and the accents of the roman font (OT1). Eight signs and
# two accents were compared with the printed page. The other places below 32 are
# TeX's; higher ones are printable codes, which the fixed maps cover.
# Macmillan's symbol font in Nature's journals has the same names and codes, and the
# names in Advent's Symbol font are the codes of Adobe's.
_ADVENT_SYMBOLS = {**{f"C{n}": sign for n, sign in enumerate(TEX_SYMBOLS)}, "C138": "]"}
_SYMBOL_NAMES = {f"C{code}": sign for code, sign in _SYMBOLS.items()}
_TEX_SIGNS: dict[str, dict[str, str]] = {
    "advp4c4e74": _ADVENT_SYMBOLS,
    "advp4c9543": _ADVENT_SYMBOLS,
    "advmacmthsyn": _ADVENT_SYMBOLS,
    "macmthsyn": _ADVENT_SYMBOLS,
    "advp697c": _SYMBOL_NAMES,
    "advpssym": _SYMBOL_NAMES,
    "advp4c4e59": {f"C{18 + n}": accent for n, accent in enumerate("`´ˇ˘¯˚¸")},
}

# MathTime (MTMI, MTSYN, MTEX ...) hands out codes from 2 on as well. The table in the PDF
# has the glyphs with an Adobe name; these are TeX's own names, which it leaves out.
_MATHTIME_FONT_RE = re.compile(r"r?mt(?:mi|sy|ex)n?b?")
_MATHTIME_SIGNS: dict[str, str] = {
    **_pairs(
        """
        Gamma1 Γ  Delta1 Δ  Theta1 Θ  Lambda1 Λ  Xi1 Ξ  Pi1 Π  Sigma1 Σ  Upsilon1 Υ
        Phi1 Φ  Psi1 Ψ  Omega1 Ω  epsilon1 ϵ  theta1 ϑ  pi1 ϖ  rho1 ϱ  sigma1 ς  phi1 ϕ
        lscript ℓ  prime ′  circledot ⊙  bardbl ‖  vextendsingle |  vextenddouble ‖
        """
    ),
    # The large signs of a formula: "parenleftbigg", "summationdisplay".
    **{
        name + size: sign
        for name, sign in _pairs(
            """
            parenleft (  parenright )  bracketleft [  bracketright ]  braceleft {
            braceright }  floorleft ⌊  floorright ⌋  ceilingleft ⌈  ceilingright ⌉
            angbracketleft ⟨  angbracketright ⟩  slash /  radical √
            """
        ).items()
        for size in ("big", "Big", "bigg", "Bigg")
    },
    **{
        name + size: sign
        for name, sign in _pairs("summation ∑  product ∏  integral ∫").items()
        for size in ("text", "display")
    },
}


def normalize_pdf_font_name(name: str) -> str:
    """Strip the 6-letter PDF subset prefix (``ABCDEF+``), also if there are two, and lowercase."""
    return _SUBSET_PREFIX_RE.sub("", name.strip()).lower()


def font_repair_map(font_name: str) -> dict[int, int] | None:
    """Return the codepoint repair map for *font_name*, or ``None`` if standard."""
    if not font_name:
        return None
    name = normalize_pdf_font_name(font_name)
    if _SYMBOL_FONT_RE.fullmatch(name):
        return _SYMBOL_MAP
    fixed = LEGACY_MATH_FONT_MAPS.get(name)
    return {**_RING_MAP, **(fixed or {})} if _RING_FONT_RE.search(name) else fixed


def repair_legacy_math_code(font_name: str, code: int) -> int:
    """Return the repaired Unicode code point for *code* in *font_name*."""
    mapping = font_repair_map(font_name)
    if mapping is None:
        return code
    return mapping.get(code, code)


def _numbered_glyph_signs(font_name: str) -> dict[str, str] | None:
    """The signs behind *font_name*'s glyph names, or ``None`` if it does not number them."""
    name = normalize_pdf_font_name(font_name)
    if _MATHTIME_FONT_RE.fullmatch(name):
        return _MATHTIME_SIGNS
    return _PI_SIGNS if _PI_FONT_RE.search(name) else _TEX_SIGNS.get(name)


def is_math_font(font_name: str) -> bool:
    """Whether chars of *font_name* may need :func:`math_font_repairs`."""
    return font_repair_map(font_name) is not None or _numbered_glyph_signs(font_name) is not None


# The parts of an object in the copy that PDFium writes, which has the parentheses
# in its strings escaped. It writes other control characters in a name as they are.
_REGULAR = rb"[^\x00\t\n\f\r ()<>\[\]{}/%]"
_TOKEN_RE = re.compile(
    rb"\((?:[^\\)]|\\.)*\)?|<<|>>|\[|\]|<[^>]*>?"
    rb"|(?P<reference>\d{1,10}) \d{1,10} R(?!" + _REGULAR + rb")"
    rb"|(?P<number>[-+]?\d{1,10})(?:\.\d*)?(?!" + _REGULAR + rb")"
    rb"|/(?P<name>" + _REGULAR + rb"*)|" + _REGULAR + rb"+",
    re.DOTALL,
)
_NAME_ESCAPE_RE = re.compile(rb"#([0-9A-Fa-f]{2})")
_CODES = range(256)
_FONTS_WITH_LISTS = ("Type1", "MMType1", "Type3")

# {font name: {code: sign}} for numbered glyphs and for characters from /ToUnicode.
# None means leave the character as read.
_Signs = dict[str, dict[int, str | None]]
_FontMaps = tuple[dict[int, int], dict[int, str | None], dict[int, str | None]]
_DOCUMENT_SIGNS: weakref.WeakKeyDictionary[Any, tuple[_Signs, _Signs]] = weakref.WeakKeyDictionary()


@dataclass(frozen=True)
class _Reference:
    """The number of the object that another one refers to."""

    number: int


def _parse_object(data: bytes, start: int) -> Any:
    """The PDF object at *start* in *data*, or None if there is none.

    A dictionary is a dict, an array a list, a name a str and a number an int,
    without its decimals. Anything else in them, such as a string, is None.
    """
    levels: list[list[Any]] = [[]]
    for token in _TOKEN_RE.finditer(data, start):
        text = token[0]
        if text in (b"<<", b"["):
            levels.append([])
            continue
        value: Any = None
        if text in (b">>", b"]"):
            if len(levels) == 1:
                break
            value = levels.pop()
            if text == b">>":
                pairs = zip(value[::2], value[1::2], strict=False)
                value = {key: item for key, item in pairs if isinstance(key, str)}
        elif token["reference"]:
            value = _Reference(int(token["reference"]))
        elif token["number"]:
            value = int(token["number"])
        elif token["name"] is not None:
            name = _NAME_ESCAPE_RE.sub(lambda m: bytes([int(m[1], 16)]), token["name"])
            value = name.decode("latin-1")
        if len(levels) == 1:
            return value
        levels[-1].append(value)
    return None


def _object_starts(data: bytes) -> dict[int, int]:
    """{number: position} of the objects in the copy *data*, from the table at its end."""
    starts: dict[int, int] = {}
    table = int(data[data.rindex(b"startxref") + len(b"startxref") :].split()[0])
    number = 0
    for line in data[table:].splitlines()[1:]:
        fields = line.split()
        if len(fields) == 2:  # a section: its first number and its length
            number = int(fields[0])
        elif len(fields) == 3:
            if fields[2] == b"n":
                starts[number] = int(fields[0])
            number += 1
        else:
            break
    return starts


class _SavedObjects:
    """The objects in the copy of a PDF that PDFium writes.

    Each is found by its place in the copy's table and read only as far as its
    dictionary goes, so nothing in a stream can pass for an object.
    """

    def __init__(self, data: bytes) -> None:
        self._data = data
        self._starts = _object_starts(data)
        self._read: dict[int, Any] = {}
        self._places = sorted((start, number) for number, start in self._starts.items())

    def resolved(self, value: Any) -> Any:
        """*value*, or the object that it refers to."""
        if not isinstance(value, _Reference):
            return value
        if value.number not in self._read:
            start = self._starts.get(value.number, len(self._data))
            header = f"{value.number} 0 obj".encode()
            found = self._data.startswith(header, start)
            self._read[value.number] = (
                _parse_object(self._data, start + len(header)) if found else None
            )
        return self._read[value.number]

    def _ranges(self) -> Iterator[tuple[int, int, int]]:
        for i, (start, number) in enumerate(self._places):
            end = self._places[i + 1][0] if i + 1 < len(self._places) else len(self._data)
            yield number, start, end

    def with_key(self, key: bytes) -> Iterator[Any]:
        """The objects that have *key* somewhere in their part of the copy."""
        for number, start, end in self._ranges():
            if self._data.find(key, start, end) >= 0:
                yield self.resolved(_Reference(number))

    def tables(self, numbers: set[int]) -> Iterator[tuple[int, bytes]]:
        """Only the objects referenced by /ToUnicode in the fonts of interest."""
        for number, start, end in self._ranges():
            if number in numbers:
                yield number, self._data[start:end]


def _decoded_signs(objects: _SavedObjects, fonts: dict[str, set[int]], numbered: _Signs) -> _Signs:
    """Protect the characters that the PDF actually supplies for each PLOS font.

    PDFium also reports a printable code without a table entry as a successful
    decoding. Check the table's outputs, keeping subset tags distinct. If a
    table gives the unknown character, use the glyph name or the fixed slot
    only when all entries giving that character agree on the repair.
    """
    if not fonts:
        return {}
    from bibr.ocr.font_tables import read_unicode_tables

    wanted = {number for numbers in fonts.values() for number in numbers}
    tables = read_unicode_tables(objects.tables(wanted))
    decoded: _Signs = {}
    for base_font, numbers in fonts.items():
        name = normalize_pdf_font_name(base_font)
        fixed = _PLOS_MAPS[name]
        listed = numbered.get(name, {})
        signs: dict[int, str | None] = {}
        for number in numbers:
            for slot, text in tables.get(number, {}).items():
                for char in text:
                    code = ord(char)
                    if char != "\ufffd" and (char.isprintable() or char.isspace()):
                        if code in fixed:
                            signs[code] = None
                        continue
                    if code in fixed:  # A known private code of the Symbol font.
                        continue
                    sign = listed.get(slot, chr(fixed[slot]) if slot in fixed else None)
                    signs[code] = sign if signs.get(code, sign) == sign else None
        decoded[base_font] = signs
    return decoded


def _read_document_signs(pdf: Any) -> tuple[_Signs, _Signs]:
    copy = io.BytesIO()
    pdf.save(copy)
    objects = _SavedObjects(copy.getvalue())
    resolved = objects.resolved
    lists: dict[tuple[int, int], dict[int, str | None]] = {}

    def listed_signs(differences: Any, known: dict[str, str]) -> dict[int, str | None]:
        """The signs in a /Differences array: a code, the glyph names from there on, and
        so on. None if it holds anything else, which PDFium reads by rules of its own."""
        # Many fonts can share one array, and objects keeps every one that it has read.
        key = (id(differences), id(known))
        if key not in lists:
            listed: dict[int, str | None] = {}
            code = 0
            for item in map(resolved, differences if isinstance(differences, list) else ()):
                if isinstance(item, str):
                    if code in _CODES:
                        listed[code] = known.get(item)
                    code += 1
                elif isinstance(item, int):
                    code = item
                else:
                    listed = {}
                    break
            lists[key] = listed
        return lists[key]

    # For each name, the lists of its fonts.
    fonts: dict[str, dict[int, dict[int, str | None]]] = {}
    tables: dict[str, set[int]] = {}
    unknown_name = False
    pending = list(objects.with_key(b"/BaseFont"))
    while pending:
        font = pending.pop()
        if isinstance(font, list):
            pending += font
        if not isinstance(font, dict):
            continue
        pending += font.values()
        if "BaseFont" not in font:
            continue
        base_font = resolved(font["BaseFont"])
        if not isinstance(base_font, str):
            unknown_name = True  # PDFium also takes a string, so this can be any font.
            continue
        name = normalize_pdf_font_name(base_font)
        table = font.get("ToUnicode")
        if name in _PLOS_MAPS and isinstance(table, _Reference):
            tables.setdefault(base_font, set()).add(table.number)
        known = _numbered_glyph_signs(name)
        if known is None:
            continue
        # PDFium takes no list for a composite font, can go by the codes in a TrueType
        # font, and takes none from a stream, which has a length.
        differences = None
        if resolved(font.get("Subtype")) in _FONTS_WITH_LISTS:
            encoding = resolved(font.get("Encoding"))
            if isinstance(encoding, dict) and "Length" not in encoding:
                differences = resolved(encoding.get("Differences"))
        listed = listed_signs(differences, known)
        fonts.setdefault(name, {})[id(listed)] = listed

    signs: _Signs = {}
    if unknown_name:
        fonts.clear()  # No consensus on glyph names. The explicit mappings still count.
    for name, group in fonts.items():
        signs[name] = {}
        for code in {code for listed in group.values() for code in listed}:
            meanings = {listed.get(code) for listed in group.values()}
            signs[name][code] = meanings.pop() if len(meanings) == 1 else None
    return signs, _decoded_signs(objects, tables, signs)


def _document_signs(pdf: Any, *, decoded: bool = False) -> _Signs:
    """The numbered glyphs or explicitly decoded characters of *pdf*, read once.

    PDFium has no call for a font's glyph names. The copy it saves holds every
    font dictionary as plain text, though, also where the file itself keeps them
    in compressed object streams, and saving leaves the open document as it is.
    PDFium can report a font without its subset tag, so the sign of a code is known
    only if every font of that name lists the same one.
    """
    signs = _DOCUMENT_SIGNS.get(pdf)
    if signs is None:
        try:
            signs = _read_document_signs(pdf)
        except Exception:  # noqa: BLE001 - without the names the glyphs stay unmapped
            logger.debug("The glyph names of the math fonts cannot be read", exc_info=True)
            signs = {}, {}
        _DOCUMENT_SIGNS[pdf] = signs
    return signs[1] if decoded else signs[0]


def _is_degree_sign(
    unicode_at: Callable[[int], int],
    box_at: Callable[[int], tuple[float, float, float, float]],
    index: int,
    count: int,
) -> bool:
    """Whether the ring at *index* stands right behind a digit or before the C of "°C".

    pdfium can set a line break before a raised ring, so the digit before one counts where
    the two overlap in height. The ring of a list stands below the line that ends there.
    """
    place = index - 1
    while place >= 0 and unicode_at(place) in (0x0A, 0x0D):
        place -= 1
    if place >= 0 and chr(unicode_at(place)).isdecimal():
        if place == index - 1:
            return True
        (_, low, _, high), (_, ring_low, _, ring_high) = box_at(place), box_at(index)
        if ring_low < high and low < ring_high:
            return True
    places = range(index + 1, min(count, index + 5))
    after = "".join(chr(unicode_at(place)) for place in places).lstrip()
    return after[:1] in ("C", "F") and not after[1:2].isalnum()


_POINTS = {0x3A: 0x2E, 0x3B: 0x2C}  # ':' -> '.', ';' -> ','
_COLON_BEFORE_DIGIT_RE = re.compile(r"[:;](?=\d)")
# Of the height of a digit: a colon has 0.6 or more, a comma 0.45 or less, a point 0.2.
_MAX_POINT_HEIGHT = 0.5


def _points_called_colons(textpage: Any) -> dict[int, int]:
    """The ":" and ";" before a digit that are drawn as one dot or a comma."""
    import pypdfium2 as pdfium

    raw, handle = pdfium.raw, textpage.raw
    count = textpage.count_chars()
    units = (ctypes.c_ushort * (count + 1))()
    length = raw.FPDFText_GetText(handle, 0, count, units)
    text = bytes(units)[: 2 * length].decode("utf-16-le", "surrogatepass")
    get_angle = getattr(raw, "FPDFText_GetCharAngle", lambda *_: 0.0)

    points: dict[int, int] = {}
    for match in _COLON_BEFORE_DIGIT_RE.finditer(text):
        # PDFium counts in UTF-16 units.
        place = len(text[: match.start()].encode("utf-16-le", "surrogatepass")) // 2
        index = raw.FPDFText_GetCharIndexFromTextIndex(handle, place)
        if not 0 <= index < count - 1:
            continue
        code = raw.FPDFText_GetUnicode(handle, index)
        if code not in _POINTS:
            continue
        sign, digit = textpage.get_charbox(index), textpage.get_charbox(index + 1)
        # A line that runs up the page has its height in the width of the boxes.
        upright = abs(math.sin(max(0.0, get_angle(handle, index)))) < 0.7
        low, high = (1, 3) if upright else (0, 2)
        if 0 < sign[high] - sign[low] < _MAX_POINT_HEIGHT * (digit[high] - digit[low]):
            points[index] = _POINTS[code]
    return points


def math_font_repairs(textpage: Any, *, enabled: bool | None = None) -> dict[int, int]:
    """``{char index: code point}`` of the chars that a font draws as another sign.

    *enabled* False says that the page has no math font (:func:`is_math_font`).
    A page without one costs a look at the text object of each char. Runs under
    ``pdfium_lock``, like every read of a text page.
    """
    import pypdfium2 as pdfium

    if not isinstance(textpage, pdfium.PdfTextPage):
        return {}
    signs = {} if enabled is False else _math_font_signs(textpage)
    return {**_points_called_colons(textpage), **signs}


def _math_font_signs(textpage: Any) -> dict[int, int]:
    """The chars that a math font draws as another sign, by the font's name."""
    import pypdfium2 as pdfium

    from bibr.ocr import _pdfium_bulk
    from bibr.ocr.char_styles import text_obj_addr_fn

    raw = pdfium.raw
    get_object = getattr(raw, "FPDFText_GetTextObject", None)
    get_font = getattr(raw, "FPDFTextObj_GetFont", None)
    get_font_name = getattr(raw, "FPDFFont_GetBaseFontName", None)
    object_address = text_obj_addr_fn(get_object)
    if object_address is None or get_object is None or get_font is None or get_font_name is None:
        return {}
    handle = textpage.raw
    count = textpage.count_chars()
    objects = None
    if _pdfium_bulk.reader is not None:
        objects = _pdfium_bulk.reader.object_ids(textpage, count)
    if objects is None:
        objects = [object_address(handle, index) for index in range(count)]
    # Each text object has one font: look it up at the object's first char.
    first_char: dict[int, int] = {}
    for index, address in enumerate(objects):
        if address and address not in first_char:
            first_char[address] = index

    name_buffer = ctypes.create_string_buffer(256)
    font_maps: dict[int, _FontMaps] = {}
    object_maps: dict[int, _FontMaps] = {}
    for address, index in first_char.items():
        font = get_font(get_object(handle, index))
        font_address = ctypes.cast(font, ctypes.c_void_p).value if font else None
        if not font_address:
            continue
        if font_address not in font_maps:
            length = get_font_name(font, name_buffer, len(name_buffer))
            name = ""
            if 0 < length <= len(name_buffer):
                name = name_buffer.raw[: length - 1].decode("latin-1")
            numbered: dict[int, str | None] = {}
            decoded: dict[int, str | None] = {}
            normalized = normalize_pdf_font_name(name)
            if _numbered_glyph_signs(name) is not None:
                signs = _document_signs(textpage.page.pdf)
                numbered = signs.get(normalized, {})
            if normalized in _PLOS_MAPS:
                decoded = _document_signs(textpage.page.pdf, decoded=True).get(name, {})
            font_maps[font_address] = (font_repair_map(name) or {}, numbered, decoded)
        if any(font_maps[font_address]):
            object_maps[address] = font_maps[font_address]
    if not object_maps:
        return {}

    repairs: dict[int, int] = {}
    for index, address in enumerate(objects):
        if address not in object_maps:
            continue
        fixed, numbered, decoded = object_maps[address]
        code = raw.FPDFText_GetUnicode(handle, index)
        if code in numbered or code in decoded:
            source = numbered if raw.FPDFText_HasUnicodeMapError(handle, index) == 1 else decoded
            if code in source:
                sign = source[code]
                if sign is not None:
                    repairs[index] = ord(sign)
                continue
        if code in fixed and (
            code not in _RINGS
            or _is_degree_sign(
                lambda place: raw.FPDFText_GetUnicode(handle, place),
                textpage.get_charbox,
                index,
                count,
            )
        ):
            repairs[index] = fixed[code]
    return repairs
