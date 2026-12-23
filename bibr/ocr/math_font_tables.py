"""Plain letters from the fonts that PDFs draw formulas with.

A font in a PDF has a table, ``/ToUnicode``, of the character that each of its codes
stands for, and PDFium reports what the table says. For formulas it often says
something that no reader of the text looks for:

* **Styled letters.** Word's equation editor and LaTeX write ``𝑝 < .001``, whose
  first letter is not a "p" but U+1D45D.
* **Repeated letters.** In PDFs that Adobe's programs export, the table can have such
  a letter two or four times for one glyph: ``𝑝𝑝 < .001``.
* **False letters.** Springer's journals set inline formulas in STIX Two Math, and in
  many of their PDFs from 2026 the table of this font gives about half of the codes
  a letter from another formula. ``F(1, 23) = 14.98`` was read as
  ``𝐹𝐹𝐹𝐹𝐹 23𝐹 𝛼 𝐹4𝛼98``, with nothing to show that it is wrong.

A false letter can be put right: the codes are the numbers that the glyphs have in the
font itself, which are the same in every release of it (``bibr/data/stix_two_math.json``).

The tables are repaired in the bytes of the PDF before PDFium opens it, so everything
that reads the text sees the same characters. A new table is written over the old one
and is never longer, so nothing else in the file moves. PDFium does not draw with these
tables: the pages look the same.
"""

from __future__ import annotations

import json
import logging
import re
import unicodedata
import zlib
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cache
from importlib import resources
from itertools import chain

logger = logging.getLogger(__name__)

# Styled letters and digits. The italic h is outside their block: it is Planck's constant.
_STYLED = re.compile("[\U0001d400-\U0001d7ff\u210e]")
_STYLED_HEX = re.compile(rb"D835\s*D[C-F]", re.IGNORECASE)

_STREAM = re.compile(rb"stream\r?\n")
_OBJECT = re.compile(rb"(\d+)\s+\d+\s+obj\b")
_WORD = re.compile(rb"<[0-9A-Fa-f\s]*>|\[|\]")
_STIX_TWO_MATH = re.compile(rb"/BaseFont\s*/(?:[A-Z]{6}\+)*STIXTwoMath[\w-]*")
_TO_UNICODE = re.compile(rb"/ToUnicode\s+(\d+)\s+\d+\s+R")

_HEAD_BYTES = 2048  # a table says "begincmap" within its first few hundred bytes
_DICTIONARY_BYTES = 1000
# A small file can unpack to much more. These limits are for a whole PDF, and far
# above what one with real fonts needs.
_MAX_BYTES = 1 << 26
_MAX_CODES = 1 << 16
_SECTION_ENTRIES = 100  # the most that the PDF reference allows


@dataclass(frozen=True)
class _Stream:
    """A stream of the PDF: its object's number, its place in the file, its unpacked text."""

    number: int
    start: int
    end: int
    packed: bool
    text: bytes


def _streams(pdf: bytes, *, head: bytes = b"", dictionary: bytes = b"") -> Iterator[_Stream]:
    """The streams that have *head* near their beginning and *dictionary* in their dictionary."""
    place = 0
    left = _MAX_BYTES
    while left > 0 and (keyword := _STREAM.search(pdf, place)):
        place = start = keyword.end()
        if pdf.endswith(b"end", 0, keyword.start()):
            continue
        first = pdf[start : start + _HEAD_BYTES]
        # Packed (Flate) data begins with these two bytes.
        packed = len(first) > 1 and first[0] & 15 == 8 and int.from_bytes(first[:2]) % 31 == 0
        try:
            if head not in (_unpacked(first, _HEAD_BYTES)[0] if packed else first):
                continue
        except zlib.error:
            continue
        objects = list(_OBJECT.finditer(pdf, max(0, start - _DICTIONARY_BYTES), start))
        entries = pdf[objects[-1].end() : keyword.start()] if objects else b""
        if dictionary not in entries or b"/DecodeParms" in entries:
            continue
        place = pdf.find(b"endstream", start)
        if place < 0:
            return
        text = pdf[start:place].rstrip(b"\r\n")
        end = start + len(text)
        if packed:
            try:
                text, rest = _unpacked(pdf[start:place], left)
            except zlib.error:
                continue
            left -= len(text)
            if rest is None:
                continue
            end = place - rest
        yield _Stream(int(objects[-1][1]) if objects else -1, start, end, packed, text)


def _unpacked(data: bytes, size: int) -> tuple[bytes, int | None]:
    """The first *size* bytes in *data*, and what follows the packed data, None if it goes on."""
    unpack = zlib.decompressobj()
    text = unpack.decompress(data, size)
    return text, len(unpack.unused_data) if unpack.eof else None


def _characters(digits: str) -> str:
    return bytes.fromhex(digits.zfill(4) if digits else "").decode("utf-16-be")


def _read_table(table: bytes, limit: int = _MAX_CODES) -> tuple[dict[int, str], int]:
    """``{code: characters}`` of *table*, and how many digits it writes a code with."""
    characters: dict[int, str] = {}
    digits = entries = 0
    for part in table.split(b"beginbf")[1:]:
        section, _, _ = part.partition(b"endbf")
        words = [re.sub(rb"[<>\s]", b"", word).decode() for word in _WORD.findall(section)]
        place = 0
        while place < len(words):
            digits = max(digits, len(words[place]))
            first = last = int(words[place], 16)
            if section.startswith(b"range"):
                place += 1
                last = int(words[place], 16)
            entries += last - first + 1
            if last >= _MAX_CODES or entries > limit:
                raise ValueError("too many codes")
            if words[place + 1] == "[":
                close = words.index("]", place)
                listed = map(_characters, words[place + 2 : close])
                characters.update(zip(range(first, last + 1), listed, strict=False))
                place = close + 1
                continue
            text = _characters(words[place + 1])
            for code in range(first, last + 1) if text else ():
                characters[code] = text[:-1] + chr(ord(text[-1]) + code - first)
            place += 2
    return characters, digits


def _write_table(characters: dict[int, str], digits: int) -> bytes:
    # Codes that follow each other: the first one, and what each stands for.
    runs: list[tuple[int, list[str]]] = []
    for code, text in sorted(characters.items()):
        if not runs or code != runs[-1][0] + len(runs[-1][1]) or code % 256 == 0:
            runs.append((code, []))
        runs[-1][1].append(f"<{text.encode('utf-16-be').hex()}>")
    entries = [
        f"<{first:0{digits}x}><{first + len(run) - 1:0{digits}x}>[{''.join(run)}]"
        for first, run in runs
    ]
    lines = ["begincmap", "1 begincodespacerange", f"<{'0' * digits}><{'f' * digits}>"]
    lines.append("endcodespacerange")
    for place in range(0, len(entries), _SECTION_ENTRIES):
        section = entries[place : place + _SECTION_ENTRIES]
        lines += [f"{len(section)} beginbfrange", *section, "endbfrange"]
    return "\n".join([*lines, "endcmap"]).encode()


def _plain(text: str) -> str:
    """*text* with plain letters instead of styled ones, and one letter for a repeated one."""
    if len(set(text)) == 1 and _STYLED.match(text):
        text = text[0]
    return _STYLED.sub(lambda letter: unicodedata.normalize("NFKC", letter[0]), text)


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


def _stix_two_math_tables(pdf: bytes) -> set[int]:
    """The numbers of the objects that hold the tables of fonts called STIX Two Math."""
    numbers: set[int] = set()
    packed = (stream.text for stream in _streams(pdf, dictionary=b"/ObjStm"))
    for text in chain([pdf], packed):
        for font in _STIX_TWO_MATH.finditer(text):
            start = text.rfind(b"<<", max(0, font.start() - _DICTIONARY_BYTES), font.start())
            end = text.find(b">>", font.end(), font.end() + _DICTIONARY_BYTES)
            table = _TO_UNICODE.search(text, start, end) if min(start, end) >= 0 else None
            if table:
                numbers.add(int(table[1]))
    return numbers


def _repaired(characters: dict[int, str], *, stix_two_math: bool) -> dict[int, str]:
    plain = {code: _plain(text) for code, text in characters.items()}
    if not stix_two_math:
        return plain
    glyphs = {code: _stix_two_math()[code] for code in plain if code in _stix_two_math()}
    # Every false entry is a styled letter. If signs and digits differ as well, the
    # program that wrote the PDF gave the glyphs numbers of its own.
    right = sum(plain[code] == glyph for code, glyph in glyphs.items())
    differ = sum(
        plain[code] != glyph and not _STYLED.search(characters[code])
        for code, glyph in glyphs.items()
    )
    return {**plain, **glyphs} if right > differ else plain


def plain_math_letters(pdf: bytes) -> bytes:
    """*pdf* with plain letters in the tables of its math fonts, or *pdf* itself without such."""
    repaired = bytearray()
    stix_two_math: set[int] = set()
    left = _MAX_CODES
    for table in _streams(pdf, head=b"begincmap"):
        if not _STYLED_HEX.search(table.text):
            continue
        if not repaired:
            repaired += pdf
            stix_two_math = _stix_two_math_tables(pdf)
        try:
            characters, digits = _read_table(table.text, left)
            left -= len(characters)
            named = _repaired(characters, stix_two_math=table.number in stix_two_math)
            text = _write_table(named, digits)
        except (ValueError, IndexError):
            logger.debug("Font table %d cannot be read", table.number, exc_info=True)
            continue
        if table.packed:
            text = zlib.compress(text, 9)
        room = table.end - table.start
        if len(text) > room:
            logger.debug("Font table %d needs %d bytes, has %d", table.number, len(text), room)
            continue
        repaired[table.start : table.end] = text.ljust(room)
    return bytes(repaired) if repaired else pdf
