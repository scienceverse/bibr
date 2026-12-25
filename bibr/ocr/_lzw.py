"""The LZW packing of PDF streams, which Ghostscript 9 gives the tables of its fonts.

Codes have 9 to 12 bits, the highest bit first. 256 clears the list of byte strings, 257
ends the data, and the codes from 258 on number the strings in the order in which they came
up. The width grows one code early, as the PDF reference has it.
"""

from __future__ import annotations

_CLEAR, _END, _FIRST, _LAST = 256, 257, 258, 4094
_BYTES = [bytes([value]) for value in range(256)] + [b"", b""]


def decompress(data: bytes, size: int) -> tuple[bytes, int | None]:
    """The first *size* bytes packed in *data*, and how many bytes of *data* follow the end.

    None instead of a number says that the packed data goes on. Raises ValueError if *data*
    is not packed like this.
    """
    text = bytearray()
    strings = list(_BYTES)
    last = b""
    bits = count = 0
    width = 9
    for place, byte in enumerate(data):
        bits = bits << 8 | byte
        count += 8
        if count < width:
            continue
        count -= width
        code = bits >> count
        bits &= (1 << count) - 1
        if code == _END:
            return bytes(text[:size]), len(data) - place - 1
        if code == _CLEAR:
            strings = list(_BYTES)
            last = b""
            width = 9
            continue
        if code < len(strings):
            string = strings[code]
        elif code == len(strings) and last:
            string = last + last[:1]
        else:
            raise ValueError("not LZW data")
        text += string
        if len(text) >= size:
            return bytes(text[:size]), None
        if last:
            strings.append(last + string[:1])
        last = string
        width = min(12, (len(strings) + 1).bit_length())
    return bytes(text), None


def compress(text: bytes) -> bytes:
    """*text* packed so that :func:`decompress` and PDFium read it."""
    data = bytearray()
    bits = count = 0

    def put(code: int, width: int) -> None:
        nonlocal bits, count
        bits = bits << width | code
        count += width
        while count >= 8:
            count -= 8
            data.append(bits >> count)
            bits &= (1 << count) - 1

    put(_CLEAR, 9)
    numbers = {string: code for code, string in enumerate(_BYTES[:_CLEAR])}
    following = _FIRST  # the number of the next string
    string = b""
    for value in text:
        longer = string + _BYTES[value]
        if longer in numbers:
            string = longer
            continue
        put(numbers[string], following.bit_length())
        numbers[longer] = following
        following += 1
        string = _BYTES[value]
        if following == _LAST:
            put(_CLEAR, 12)
            numbers = {string: code for code, string in enumerate(_BYTES[:_CLEAR])}
            following = _FIRST
    if string:
        put(numbers[string], following.bit_length())
        following += 1
    put(_END, following.bit_length())
    if count:
        put(0, 8 - count)
    return bytes(data)
