"""The LZW packing of the tables that Ghostscript writes is read and written."""

from __future__ import annotations

import pytest

from bibr.ocr import _lzw

# The example of the PDF reference (ISO 32000-1, 7.4.4.2).
_TEXT = bytes([45, 45, 45, 45, 45, 65, 45, 45, 45, 66])
_PACKED = bytes.fromhex("800B6050220C0C8501")


def test_the_example_of_the_pdf_reference():
    assert _lzw.compress(_TEXT) == _PACKED
    assert _lzw.decompress(_PACKED, 100) == (_TEXT, 0)
    assert _lzw.decompress(_PACKED + b"\r\n", 100) == (_TEXT, 2)


@pytest.mark.parametrize("letters", [2, 256])
def test_every_length_of_the_codes(letters):
    # The codes get longer after 254, 766 and 1790 strings, and begin again after 3836.
    for size in (
        0,
        1,
        *range(250, 260),
        *range(764, 772),
        *range(1788, 1796),
        *range(3834, 3842),
        9000,
    ):
        text = bytes((n * n * 31 >> 3) % letters for n in range(size))

        assert _lzw.decompress(_lzw.compress(text), 10_000) == (text, 0)


def test_only_the_wanted_part_is_unpacked():
    packed = _lzw.compress(b"0" * 100_000)

    assert _lzw.decompress(packed, 50) == (b"0" * 50, None)
    assert _lzw.decompress(packed[:20], 100_000)[1] is None


def test_other_data_is_refused():
    with pytest.raises(ValueError, match="LZW"):
        _lzw.decompress(b"\x80\x4b\x00", 100)  # string number 300, before there is one
