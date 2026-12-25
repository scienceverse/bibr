"""The ORCID icon behind author names, as PaddleOCR-VL reads it."""

from __future__ import annotations

import time

import pytest

from bibr.ocr.normalization import normalize_ocr_output
from bibr.ocr.orcid_icons import without_orcid_icons
from bibr.ocr.profiles import PADDLE_PROFILE


@pytest.mark.parametrize(
    ("read", "printed"),
    [
        ("Ada Kim iD,1 Bea Lee iD,2 and Cem Sohn iD 1", "Ada Kim,1 Bea Lee,2 and Cem Sohn 1"),
        (r"Ada Kim\(^{1}\) iD · Bea Lee\(^{2}\) ⓘ", r"Ada Kim\(^{1}\) · Bea Lee\(^{2}\)"),
        (r"Ada Kim\(^{1*}\)\(^{ID}\), Bea Lee \({}^{ID}\)", r"Ada Kim\(^{1*}\), Bea Lee"),
        (r"Ada Kim\(^{\mathrm{iD}}\), Bea Lee", "Ada Kim, Bea Lee"),
        ("Ada Kim, 🆔 *b Bea Leec", "Ada Kim, *b Bea Leec"),
        # Each name on a line of its own: only the icon tells where one ends.
        ("ADA KIM iD BEA LEE iD", "ADA KIM\nBEA LEE"),
        # Key letters follow the name directly, as in a text layer.
        ("Ada Kim iⓘa,b and Bea Lee iⓘc", "Ada Kima,b and Bea Leec"),
        ("Ada Kim iD a,b and Bea Lee iD c", "Ada Kim a,b and Bea Lee c"),
        # Keys that the model writes as raised Unicode letters.
        ("Ada Kima iDᵃ, Bea Lee iDᵇ,ᶜ and Cem Sohnᵃ", "Ada Kimaᵃ, Bea Leeᵇ,ᶜ and Cem Sohnᵃ"),
        ("Ada Kim i⁰ᵃ, Bea Lee iDᵃᵇ", "Ada Kimᵃ, Bea Leeᵃᵇ"),
        ("Ada Kim iDª and Bea Lee iDᵇ", "Ada Kimª and Bea Leeᵇ"),
        ("Ada Kim iD\nhttps://orcid.org/0000-0001", "Ada Kim\nhttps://orcid.org/0000-0001"),
        ("Ada Kim iD https://orcid.org/0000-0001", "Ada Kim https://orcid.org/0000-0001"),
        ("Ada Kim ID orcid.org/0000-0001", "Ada Kim orcid.org/0000-0001"),
        ("Ada Kim © orcid.org/0000-0001", "Ada Kim orcid.org/0000-0001"),
    ],
)
def test_the_icon_behind_a_name_is_no_text(read, printed):
    assert without_orcid_icons(read) == printed


@pytest.mark.parametrize(
    "text",
    [
        "ORCID iD",
        "ORCID iDs",
        "Ada Kim\nORCID ID https://orcid.org/0000-0001",
        "Open Researcher and Contributor ID orcid.org/0000-0001",
        "The protein ID (iD) was unknown.",
        "Cells were stained (ID, iD).",
        "Table 2. iD: identifier",
        "with the operator L = iD − m",
        "An ORCID iD identifies each author.",
        "read on a SpectraMax® iD3 plate reader",
        "drawn with the iD editor",
        "The iD editor draws maps.",
        "Data were entered into EpiData version 4.6",
        "Participant ID and age",
        "with the phase i⁰ᵃ of the current",
        "where i⁰ is the current at rest",
        r"the score \(k^{ID}\) of an item",
        r"a mean of 3\(^{D}\)",
    ],
)
def test_other_text_stays(text):
    assert without_orcid_icons(text) == text


def test_long_empty_stretches_are_read_in_linear_time():
    text = "Ada Kim" + "\n" * 200_000 + "Bea Lee"
    started = time.perf_counter()
    assert without_orcid_icons(text) == text
    assert time.perf_counter() - started < 5


def test_a_byline_without_icons_reaches_the_later_steps():
    read = r"Ada Kim\(^{1}\) iD · Bea Lee\(^{2}\) iD"
    normalized = normalize_ocr_output(PADDLE_PROFILE, "text", read)
    assert normalized.content == "Ada Kim1 · Bea Lee2"
    assert normalized.styled == "Ada Kim<sup>1</sup> · Bea Lee<sup>2</sup>"
    assert normalized.raw_content == read
