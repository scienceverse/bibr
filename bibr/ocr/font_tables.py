"""Repair for fonts whose table gives PDFium false characters.

A font in a PDF has a table, ``/ToUnicode``, of the character that each of its codes
stands for, and PDFium reports what the table says. Some programs and publishers write
something false there, or something that no reader of the text looks for:

* **Styled letters.** Word's equation editor and LaTeX write ``𝑝 < .001``, whose
  first letter is not a "p" but U+1D45D.
* **Repeated letters.** In PDFs that Adobe's programs export, the table can have such
  a letter two or four times for one glyph: ``𝑝𝑝 < .001``.
* **False letters.** Springer's journals set inline formulas in STIX Two Math, and in
  many of their PDFs from 2026 the table of this font gives about half of the codes
  a letter from another formula. ``F(1, 23) = 14.98`` was read as
  ``𝐹𝐹𝐹𝐹𝐹 23𝐹 𝛼 𝐹4𝛼98``, with nothing to show that it is wrong. The codes are
  the numbers that the glyphs have in the font itself, which are the same in every
  release of it (``bibr/data/stix_two_math.json``).
* **Joined letters.** In PDFs of Hindawi the glyph of "ffi" is only an "f"
  (``coefcient``), and in some of Frontiers that of "ff" is nothing at all
  (``dierent``). It can be another letter as well (``eRects``). Hindawi's can also have a
  space for a digit, so that ``<0.001`` becomes ``<0.00``. The font lists the names of its
  glyphs, though, and these say what they are: ``/f_f_i``, ``/one``.
* **Missing signs.** TeX's fonts are named ``TeX_CM_...`` in PDFs of several publishers. In
  Hindawi's the table can have U+FFFD, the character for an unknown one, for ± and −. In some
  of Elsevier's it has that for all accents and Greek letters, and ``€`` for the diaeresis
  (``M€uller``). Other PDFs have the same fonts with a right table.
* **Private codes.** The Royal Society of Chemistry's typeface has "fi", "fl" and "ft"
  on codes that mean nothing in Unicode, so its papers read ``signicant``.

The tables are repaired in the bytes of the PDF before PDFium opens it, so everything
that reads the text sees the same characters. A new table is written over the old one
and is never longer, so nothing else in the file moves. The pages look the same, because
PDFium draws an embedded font without its table. An encrypted file stays as it is.
"""

from __future__ import annotations

import json
import logging
import re
import unicodedata
import zlib
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cache
from importlib import resources
from string import ascii_lowercase, ascii_uppercase

from bibr.ocr import _lzw
from bibr.ocr.math_font_repair import TEX_PLACE, TEX_PLACES

logger = logging.getLogger(__name__)

# Styled letters and digits. The italic h is outside their block: it is Planck's constant.
_STYLED = re.compile("[\U0001d400-\U0001d7ff\u210e]")
_STYLED_HEX = re.compile(rb"D835\s*D[C-F]", re.IGNORECASE)

_STREAM = re.compile(rb"stream\r?\n")
_NUMBER = re.compile(rb"(\d+)\s+\d+\s+$")
_COMMENT = re.compile(rb"%[^\r\n]*")
_WORD = re.compile(rb"<[0-9A-Fa-f\s]*>|\[|\]")
_SPACE_HEX = re.compile(rb"<\s*0020\s*>")
# Tables that build on another one, or that number glyphs instead of naming characters.
_OTHER_TABLE = re.compile(rb"usecmap|-UCS2|begincid")
_BASE_FONT = re.compile(rb"/BaseFont\s*/(?:[A-Z]{6}\+)*([^\s/<>\[\]()]*)")
_TO_UNICODE = re.compile(rb"/ToUnicode\s+(\d{1,10})\s+\d+\s+R")
_ENCODING = re.compile(rb"/Encoding\s+(\d{1,10})\s+\d+\s+R")
_NAMES = re.compile(rb"/Differences\s*\[([^\]]{0,4000})\]")
_CODE_OR_NAME = re.compile(rb"(\d+)|/([^\s/<>\[\]()]*)")

_HEAD_BYTES = 2048  # a table says "begincmap" within its first few hundred bytes
_LZW_HEAD = _lzw.compress(b"/CIDInit")[:9]  # and begins with this word
_LZW_BYTES = 1 << 13  # Ghostscript's tables are shorter than this
_DICTIONARY_BYTES = 1000
_FONT_BYTES = 4000  # a font's dictionary can hold the widths of 256 glyphs
_MAX_CODE = 0xFFFF
_SECTION_ENTRIES = 100  # the most that the PDF reference allows
_LONG = 6  # from here on, a range of characters takes less room than their list
# STIX Two Math has its signs, digits and styled letters above this number. Programs that
# number the glyphs anew begin with 1.
_FIRST_KNOWN_GLYPH = 256
_LATIN = ascii_uppercase + ascii_lowercase
_LETTERS = frozenset(_LATIN)

# The names of the glyphs for ASCII characters. A joined glyph has several: "f_f_i".
_SIGN_NAMES = (
    "exclam quotedbl numbersign dollar percent ampersand quotesingle parenleft parenright "
    "asterisk plus comma hyphen period slash zero one two three four five six seven eight nine "
    "colon semicolon less equal greater question at bracketleft backslash bracketright "
    "asciicircum underscore grave braceleft bar braceright asciitilde"
)
_GLYPHS = {letter: letter for letter in _LATIN} | dict(
    zip(
        _SIGN_NAMES.split(),
        (chr(code) for code in range(33, 127) if chr(code) not in _LATIN),
        strict=True,
    )
)

# The Royal Society of Chemistry's typeface (regular, bold and italic). Read off words in
# 37 of its papers: thousands for "fi", "fl" and "ft", and a few names for the others,
# which are in alphabetical order: Wolfbeis, mfhassanien, Kafkas.
_CHEMISTRY_FONT = re.compile(rb"AdvOT(?:999035f4|aa6301a5\.B|ce71c481\.I)\+e[01]")
_CHEMISTRY_LETTERS = str.maketrans(
    {
        "\ue092": "fb",
        "\ue098": "fh",
        "\ue09b": "fk",
        "\ue09d": "ft",
        "\ue103": "fi",
        "\ue104": "fl",
    }
)

_TEX_FONTS = {
    b"TeX_CM_Roman": "roman",
    b"TeX_CM_Maths_Italic": "italic",
    b"TeX_CM_Maths_Symbols": "symbols",
    b"TeX_CM_Bold_Maths_Symbols": "symbols",
}


# A small file can unpack to much more than its size. So the time that a PDF takes is
# estimated on the way, in nanoseconds, and one that would take longer than this stays as
# it is.
_MAX_TIME = 1_000_000_000
_TIME_FOR_STREAM = 6_000
_TIME_FOR_LZW = 4_000_000
_TIME_FOR_BYTE = 20  # to unpack it and look through it
_TIME_FOR_FONT = 50_000
_TIME_FOR_SIGN = 400  # of a table or a list of names, to read it and put it right


class _TooLong(Exception):
    """This PDF would take too long."""


class _Clock:
    """The time that is left for one PDF."""

    def __init__(self) -> None:
        self.left = _MAX_TIME

    def spend(self, time: int) -> None:
        self.left -= time
        if self.left < 0:
            raise _TooLong


@dataclass(frozen=True)
class _Stream:
    """A stream of the PDF: its object's number, its place in the file, its unpacked text."""

    number: int
    start: int
    end: int
    packing: str
    text: bytes

    def packed(self, text: bytes) -> bytes:
        """*text* in the packing of this stream."""
        if self.packing == "flate":
            return zlib.compress(text, 9)
        return _lzw.compress(text) if self.packing == "lzw" else text


@dataclass(frozen=True)
class _Font:
    """The numbers of the objects with a font's table and its glyph names, and its kind."""

    table: int
    names: int
    kind: str


def _object_before(pdf: bytes, place: int) -> tuple[int, int]:
    """The number of the object that *place* is in, near its beginning, and where it begins."""
    start = pdf.rfind(b"obj", max(0, place - _DICTIONARY_BYTES), place)
    number = _NUMBER.search(pdf, max(0, start - 20), start) if start > 0 else None
    return (int(number[1]), start) if number else (-1, place)


def _streams(pdf: bytes, clock: _Clock) -> Iterator[_Stream]:
    """The streams that hold a font's table or a pack of objects."""
    place = 0
    while keyword := _STREAM.search(pdf, place):
        clock.spend(_TIME_FOR_STREAM)
        place = start = keyword.end()
        if pdf.endswith(b"end", 0, keyword.start()):
            continue
        number, header = _object_before(pdf, keyword.start())
        entries = pdf[header : keyword.start()]
        first = pdf[start : start + _HEAD_BYTES]
        packing = ""
        if len(first) > 1 and first[0] & 15 == 8 and int.from_bytes(first[:2]) % 31 == 0:
            packing = "flate"  # its data begins with two bytes like these
        elif first.startswith(_LZW_HEAD):
            packing = "lzw"
            clock.spend(_TIME_FOR_LZW)
        try:
            wanted = (
                b"/ObjStm" in entries or b"begincmap" in _unpacked(first, packing, len(first))[0]
            )
            if not wanted or b"/DecodeParms" in entries:
                continue
            place = pdf.find(b"endstream", start)
            if place < 0:
                return
            text, rest = _unpacked(pdf[start:place], packing, clock.left // _TIME_FOR_BYTE + 1)
        except (zlib.error, ValueError):
            continue
        clock.spend(_TIME_FOR_BYTE * len(text))
        if rest is not None:
            yield _Stream(number, start, place - rest, packing, text)


def _unpacked(data: bytes, packing: str, size: int) -> tuple[bytes, int | None]:
    """The first *size* bytes in *data*, and how many follow them, None if there are more."""
    if packing == "lzw":
        return _lzw.decompress(data[:_LZW_BYTES], size)
    if packing == "flate":
        unpack = zlib.decompressobj()
        text = unpack.decompress(data, size)
        return text, len(unpack.unused_data) if unpack.eof else None
    text = data.rstrip(b"\r\n")
    return text[:size], len(data) - len(text)


def _fonts(text: bytes, clock: _Clock) -> Iterator[_Font]:
    """The fonts in *text* that have a table."""
    for table in _TO_UNICODE.finditer(text):
        clock.spend(_TIME_FOR_FONT)
        start = text.rfind(b"<<", max(0, table.start() - _FONT_BYTES), table.start())
        end = text.find(b">>", table.end(), table.end() + _FONT_BYTES)
        if min(start, end) >= 0:
            name = _BASE_FONT.search(text, start, end)
            names = _ENCODING.search(text, start, end)
            yield _Font(
                int(table[1]), int(names[1]) if names else -1, _kind(name[1] if name else b"")
            )


def _kind(name: bytes) -> str:
    if name.startswith(b"STIXTwoMath"):
        return "math"
    if _CHEMISTRY_FONT.fullmatch(name):
        return "chemistry"
    return _TEX_FONTS.get(name, "")


def _glyph_names(pdf: bytes, clock: _Clock) -> dict[int, dict[int, str]]:
    """``{object number: {code: characters}}`` from the lists of glyph names in *pdf*."""
    lists: dict[int, dict[int, str]] = {}
    for found in _NAMES.finditer(pdf):
        clock.spend(_TIME_FOR_FONT + _TIME_FOR_SIGN * len(found[1]))
        number, _ = _object_before(pdf, found.start())
        if number < 0:
            continue
        names = lists[number] = {}
        code = 0
        for word in _CODE_OR_NAME.finditer(_COMMENT.sub(b"", found[1])):
            if word[1]:
                code = int(word[1])
                continue
            parts = [_GLYPHS.get(part, "") for part in word[2].decode("latin-1").split("_")]
            if all(parts):
                names[code] = "".join(parts)
            code += 1
    return lists


def _characters(digits: str) -> str:
    # A character has four digits, or eight. PDFium drops the rest.
    return bytes.fromhex(digits[: len(digits) & ~3]).decode("utf-16-be")


def _read_table(table: bytes, clock: _Clock) -> tuple[dict[int, str], int]:
    """``{code: characters}`` of *table* as PDFium reads it, and the digits of its codes.

    A table of another kind raises ValueError or IndexError, and so does a broken one:
    PDFium leaves out a whole section for one wrong entry, or if the number of entries
    before it is wrong.
    """
    clock.spend(_TIME_FOR_SIGN * len(table))
    if _OTHER_TABLE.search(table):
        raise ValueError("not a list of characters")
    characters: dict[int, str] = {}
    digits = 0
    before, *sections = _COMMENT.sub(b"", table).split(b"beginbf")
    for part in sections:
        entries = int(before.rsplit(maxsplit=1)[-1])
        before = part
        section, _, _ = part.partition(b"endbf")
        is_range = section.startswith(b"range")
        section = section.removeprefix(b"range" if is_range else b"char")
        if _WORD.sub(b"", section).strip():
            raise ValueError("another word in a section")
        words = [re.sub(rb"[<>\s]", b"", word).decode() for word in _WORD.findall(section)]
        place = 0
        while place < len(words):
            entries -= 1
            digits = max(digits, len(words[place]))
            first = last = int(words[place], 16)
            if is_range:
                place += 1
                # PDFium takes only the last byte of the code that ends a range.
                last = first & ~0xFF | int(words[place], 16) & 0xFF
            if not first <= last <= _MAX_CODE:
                raise ValueError("a wrong code")
            codes = range(first, last + 1)
            if words[place + 1] == "[":
                close = words.index("]", place)
                listed = [_characters(word) for word in words[place + 2 : close]]
                characters.update(zip(codes, listed, strict=True))
                place = close + 1
                continue
            text = _characters(words[place + 1])
            clock.spend(_TIME_FOR_SIGN * len(codes) * len(text))
            for code in codes if text else ():
                characters[code] = text[:-1] + chr(ord(text[-1]) + code - first)
            place += 2
        if entries:
            raise ValueError("a wrong number of entries")
    # For PDFium, U+FFFF stands for the first joined letter of the table.
    characters = {code: text for code, text in characters.items() if text not in ("", "\uffff")}
    if not characters:
        raise ValueError("no characters")
    return characters, digits


def read_unicode_tables(objects: Iterator[tuple[int, bytes]]) -> dict[int, dict[int, str]]:
    """Read selected /ToUnicode objects from PDFium's copy, within one PDF's budget."""
    clock = _Clock()
    tables: dict[int, dict[int, str]] = {}
    try:
        for number, data in objects:
            stream = next(_streams(data, clock), None)
            if stream is None or stream.number != number:
                continue
            # PDFium drops a malformed section, keeping the others. Here we
            # only read the entries. Rewriting a table still requires all of it.
            table: dict[int, str] = {}
            text = _COMMENT.sub(b"", stream.text)
            start = 0
            for end in re.finditer(rb"endbf(?:char|range)", text):
                section = text[start : end.start()]
                start = end.end()
                try:
                    characters, _ = _read_table(section, clock)
                except (ValueError, IndexError):
                    continue
                table.update(characters)
            tables[number] = table
    except _TooLong:
        logger.debug("The font tables of this PDF would take too long")
    return tables


def _write_table(characters: dict[int, str], digits: int) -> bytes:
    """A table of *characters*, as short as the format allows without much ado."""

    def entry(codes: list[int], to: str) -> str:
        return f"<{codes[0]:0{digits}x}><{codes[-1]:0{digits}x}>{to}"

    words = {code: f"<{text.encode('utf-16-be').hex()}>" for code, text in characters.items()}
    # Codes that follow each other, and those whose characters do so as well.
    runs: list[list[list[int]]] = []
    for code, text in sorted(characters.items()):
        before = characters.get(code - 1, "") if code % 256 else ""
        if not before:
            runs.append([[code]])
        elif len(before) == len(text) == 1 and ord(before) + 1 == ord(text) <= 0xFFFF:
            runs[-1][-1].append(code)
        else:
            runs[-1].append([code])
    entries: list[str] = []
    for run in runs:
        listed: list[int] = []
        for codes in [*run, []]:
            if listed and len(codes) not in range(1, _LONG):
                entries.append(entry(listed, f"[{''.join(words[code] for code in listed)}]"))
                listed = []
            if len(codes) < _LONG:
                listed += codes
            else:
                entries.append(entry(codes, words[codes[0]]))
    lines = ["begincmap", "1 begincodespacerange", f"<{'0' * digits}><{'f' * digits}>"]
    lines.append("endcodespacerange")
    for place in range(0, len(entries), _SECTION_ENTRIES):
        section = entries[place : place + _SECTION_ENTRIES]
        lines += [f"{len(section)} beginbfrange", *section, "endbfrange"]
    return "\n".join([*lines, "endcmap"]).encode()


def _plain_letter(styled: str) -> str:
    # 13 Latin alphabets of 52 letters come first. A few places in them are empty, because
    # the letter is elsewhere in Unicode, but fonts use them all the same.
    place = ord(styled) - 0x1D400
    if 0 <= place < 13 * len(_LATIN):
        return _LATIN[place % len(_LATIN)]
    return unicodedata.normalize("NFKC", styled)


def _plain(text: str) -> str:
    """*text* with plain letters instead of styled ones, and one letter for a repeated one."""
    if len(set(text)) == 1 and _STYLED.match(text):
        text = text[0]
    return _STYLED.sub(lambda letter: _plain_letter(letter[0]), text)


@cache
def _stix_two_math() -> dict[int, str]:
    """``{glyph number: character}``, with plain letters."""
    data = resources.files("bibr").joinpath("data", "stix_two_math.json")
    runs = json.loads(data.read_text(encoding="utf-8"))["glyphs"]
    return {
        int(first) + place: _plain(character)
        for first, run in runs.items()
        for place, character in enumerate(run)
    }


def _by_glyph_number(characters: dict[int, str]) -> dict[int, str]:
    """The *characters* of a font called STIX Two Math, put right."""
    plain = {code: _plain(text) for code, text in characters.items()}
    glyphs = {code: _stix_two_math()[code] for code in plain if code in _stix_two_math()}
    # Do the codes number the glyphs of the font? Then the true entries agree. The false
    # ones are styled letters, so a sign or digit that differs speaks against it.
    agree = sum(
        plain[code] == glyph for code, glyph in glyphs.items() if code >= _FIRST_KNOWN_GLYPH
    )
    differ = sum(
        plain[code] != glyph and not _STYLED.search(characters[code])
        for code, glyph in glyphs.items()
    )
    return {**plain, **glyphs} if agree > differ else plain


def _by_glyph_name(characters: dict[int, str], names: dict[int, str]) -> dict[int, str]:
    """*characters* with the joined letters that are cut off or wrong, and the signs that are
    a space."""
    joined: dict[int, str] = {}
    signs: dict[int, str] = {}
    agree = differ = 0
    for code, name in names.items():
        text = unicodedata.normalize("NFKC", characters.get(code, ""))
        if text == " ":
            signs[code] = name
        elif (
            name != text
            and len(name) > 1
            and (name.startswith(text) or name.isalpha() and text in _LETTERS)
        ):
            joined[code] = name
        elif text:
            agree += name == text
            differ += name != text
    # Some programs make up names, but not ones like "f_i". Those that they do make up
    # differ from the table.
    if agree > differ:
        return {**characters, **joined, **signs}
    return {**characters, **joined} if agree == differ else characters


def _by_tex_place(characters: dict[int, str], kinds: set[str]) -> dict[int, str]:
    """The characters of fonts of TeX's, of which the table does not know some.

    A code is the place in TeX's font, counted from 1 or from 0. The *kinds* of font that
    share the table can have different signs in it. Then an unknown one gets its place, and
    :mod:`bibr.ocr.math_font_repair` looks at the font of each glyph.
    """

    def sign(place: int, text: str) -> str:
        signs = {TEX_PLACES[kind].get(place, text) for kind in kinds}
        if len(signs) == 1:
            return signs.pop()
        return chr(TEX_PLACE + place) if text == "\ufffd" else text

    for first in (0, 1):
        if characters.get(first + ord("A")) == "A":  # written as if for a font of text
            return {code: sign(code - first, text) for code, text in characters.items()}
    return {
        code: sign(code - 1, text) if text == "\ufffd" else text
        for code, text in characters.items()
    }


def _may_be_false(table: bytes, names: dict[int, str], fonts: set[_Font]) -> bool:
    """Whether *table*, whose glyphs have *names*, is worth reading. Most tables are not."""
    return (
        _STYLED_HEX.search(table) is not None
        or any(font.kind == "chemistry" or font.kind in TEX_PLACES for font in fonts)
        or any(len(name) > 1 for name in names.values())
        or bool(names)
        and len(_SPACE_HEX.findall(table)) > 1
    )


def _repaired(
    characters: dict[int, str], names: dict[int, str], fonts: set[_Font]
) -> dict[int, str]:
    """What the codes stand for in a table that says *characters* and is used by *fonts*."""
    if any(font.kind == "math" for font in fonts):
        characters = _by_glyph_number(characters)
    if any(font.kind == "chemistry" for font in fonts):
        characters = {code: text.translate(_CHEMISTRY_LETTERS) for code, text in characters.items()}
    kinds = {font.kind for font in fonts}
    if kinds and kinds <= TEX_PLACES.keys() and "\ufffd" in characters.values():
        characters = _by_tex_place(characters, kinds)
    plain = {code: _plain(text) for code, text in characters.items()}
    return _by_glyph_name(plain, names)


def _new_tables(pdf: bytes, clock: _Clock) -> Iterator[tuple[int, bytes]]:
    """The tables to write over old ones, and where."""
    names = _glyph_names(pdf, clock)
    fonts: defaultdict[int, set[_Font]] = defaultdict(set)
    tables: dict[int, _Stream] = {}
    for font in _fonts(pdf, clock):
        fonts[font.table].add(font)
    for stream in _streams(pdf, clock):
        if b"begincmap" in stream.text[:_HEAD_BYTES]:
            tables[stream.number] = stream
            continue
        for font in _fonts(stream.text, clock):
            fonts[font.table].add(font)

    for number, table in tables.items():
        users = fonts[number]
        lists = {font.names for font in users}
        listed = names.get(lists.pop(), {}) if len(lists) == 1 else {}
        clock.spend(_TIME_FOR_SIGN * len(listed))
        if not _may_be_false(table.text, listed, users):
            continue
        try:
            characters, digits = _read_table(table.text, clock)
            right = _repaired(characters, listed, users)
            if right == characters:
                continue
            text = table.packed(_write_table(right, digits))
        except (ValueError, IndexError):
            logger.debug("Font table %d cannot be read", number, exc_info=True)
            continue
        room = table.end - table.start
        if len(text) <= room:
            yield table.start, text.ljust(room)
        else:
            logger.debug("Font table %d needs %d bytes, has %d", number, len(text), room)


def repaired_font_tables(pdf: bytes) -> bytes:
    """*pdf* with the right characters in the tables of its fonts, or *pdf* itself if they are."""
    try:
        tables = list(_new_tables(pdf, _Clock()))
    except _TooLong:
        logger.debug("The font tables of this PDF would take too long")
        return pdf
    if not tables:
        return pdf
    repaired = bytearray(pdf)
    for start, table in tables:
        repaired[start : start + len(table)] = table
    return bytes(repaired)
