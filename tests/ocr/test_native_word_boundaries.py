"""Word gaps and mid-line breaks are repaired from glyph geometry.

pdfium decides whitespace per text object. A PDF that draws one glyph per
positioned object (submission-system cover sheets, some generators) can come
out with no space at a word gap ("arterialand") or with a generated line break
in the middle of a line ("buyer\\r\\n-supplier", "perspective\\r\\ns"). The
fixtures draw the same shapes with Helvetica: each glyph its own object, word
gaps without a space character, word groups split around punctuation.
"""

from __future__ import annotations

import re

import pypdfium2
import pytest

from bibr.ocr.char_styles import styled_text_in_box
from bibr.ocr.native_text import (
    _build_page_char_records,
    _in_raised_list,
    _IndexedRecords,
    _reconstruct_text_from_records,
    _repair_word_boundaries,
    _spaces_inside_words,
    get_native_text_in_bbox,
)
from bibr.utils.inline_markup import ITALIC
from tests.ocr.test_watermark_text import (
    _REVIEW_WATERMARK,
    _bt,
    _line_region,
    _pdf,
    _width,
)
from tests.ocr.test_watermark_text import _body as _word_group_page

_WHOLE_PAGE = [0.0, 0.0, 1000.0, 1000.0]


def _glyph_line(text: str, x: float, y: float, *, gap: float, size: float = 10.0) -> bytes:
    """Each glyph of *text* is its own text object; a space advances by *gap* and draws nothing."""
    out = b""
    for ch in text:
        if ch == " ":
            x += gap
            continue
        out += _bt(ch, x, y, size=size)
        x += _width(ch, size)
    return out


def _letter_spaced(text: str, x: float, y: float, *, spacing: float, size: float = 10.0) -> bytes:
    out = b""
    for ch in text:
        out += _bt(ch, x, y, size=size)
        x += _width(ch, size) + spacing
    return out


def _page_text(pdf_bytes: bytes) -> str:
    """Region text of the whole page from a text page built without the watermark strip."""
    doc = pypdfium2.PdfDocument(pdf_bytes)
    try:
        textpage = doc[0].get_textpage()
        try:
            records = _build_page_char_records(textpage)
        finally:
            textpage.close()
    finally:
        doc.close()
    return _reconstruct_text_from_records(records, 0.0, 0.0, 612.0, 792.0)


def test_word_gap_without_a_space_glyph_gets_a_space():
    """A cover sheet's title line: pdfium emits "majorarterialandvenous"."""
    pdf_bytes = _pdf(_glyph_line("major arterial and venous diseases: a cohort", 72, 700, gap=1.6))

    assert get_native_text_in_bbox(pdf_bytes, 0, _WHOLE_PAGE) == (
        "major arterial and venous diseases: a cohort"
    )


def test_generated_breaks_between_one_glyph_objects_are_joined():
    """pdfium breaks the line before every one-glyph object of the same line."""
    pdf_bytes = _pdf(_glyph_line("major arterial and venous", 72, 700, gap=2.9))

    assert get_native_text_in_bbox(pdf_bytes, 0, _WHOLE_PAGE) == "major arterial and venous"


def test_generated_break_before_punctuation_on_the_same_baseline_is_joined():
    """The review-copy shape: "buyer\\r\\n-supplier", "perspective\\r\\ns, we argue"."""
    text = _page_text(_pdf(_REVIEW_WATERMARK + _word_group_page()))

    assert "buyer-supplier projects, are exposed" in text
    assert "the perspectives, we argue" in text
    assert "\r\n-" not in text
    assert "perspective\r\ns" not in text


@pytest.mark.parametrize("spacing", [0.9, 1.1, 1.45, 1.6])
def test_letter_spaced_heading_is_one_word(spacing):
    """Every gap is word-sized. pdfium makes "ABST R A C T" of the widest."""
    pdf_bytes = _pdf(_letter_spaced("ABSTRACT", 72, 700, spacing=spacing))

    assert get_native_text_in_bbox(pdf_bytes, 0, _WHOLE_PAGE) == "ABSTRACT"


def test_letters_as_far_apart_as_words_keep_their_spaces():
    """They can be words of one letter."""
    pdf_bytes = _pdf(_letter_spaced("ABSTRACT", 72, 700, spacing=3.0))

    assert get_native_text_in_bbox(pdf_bytes, 0, _WHOLE_PAGE) == "A B S T R A C T"


def test_tight_glyphs_of_one_word_are_not_split():
    pdf_bytes = _pdf(_glyph_line("Association", 72, 700, gap=0.0))

    assert get_native_text_in_bbox(pdf_bytes, 0, _WHOLE_PAGE) == "Association"


def test_affiliation_superscript_stays_attached():
    """A raised, smaller "1" before "Department" is not on the word's line."""
    marker = _bt("1", 72.0, 704.0, size=6.0)
    word = _bt("Department of Psychology", 72.0 + _width("1", 6.0) + 1.5, 700.0)

    text = get_native_text_in_bbox(_pdf(marker + word), 0, _WHOLE_PAGE)

    assert "1 Department" not in text
    assert text.replace("\r\n", "") == "1Department of Psychology"


def test_printed_spaces_and_line_breaks_are_untouched():
    lines = _bt("First printed line of text.", 72, 700) + _bt("Second line.", 72, 686)

    assert get_native_text_in_bbox(_pdf(lines), 0, _WHOLE_PAGE) == (
        "First printed line of text.\r\nSecond line."
    )


def test_region_fill_of_a_glyph_by_glyph_title():
    from bibr.ocr.native_text import fill_regions_from_native_text

    pdf_bytes = _pdf(_glyph_line("Association of COVID-19 with venous", 72, _line_y(0), gap=1.6))
    regions = [_line_region(0, "doc_title")]

    fill_regions_from_native_text(pdf_bytes, [regions], min_chars=3)

    assert regions[0]["content"] == "Association of COVID-19 with venous"


def _line_y(index: int) -> float:
    from tests.ocr.test_watermark_text import _baseline

    return _baseline(index)


def _spaced_glyphs(text: str, x: float, y: float, *, loose: str, gap: float, size: float = 10.0):
    """One object per glyph: *gap* points around the glyphs in *loose*, 0.2 pt elsewhere."""
    out = b""
    for index, ch in enumerate(text):
        out += _bt(ch, x, y, size=size)
        following = text[index + 1] if index + 1 < len(text) else ""
        x += _width(ch, size) + (gap if ch in loose or following in loose else 0.2)
    return out


def test_loosely_set_doi_link_gets_no_extra_space():
    """A justified reference line spaces the dots and slashes of its DOI link:
    "https ://doi . org / 10 . 0000 /" broke the DOI."""
    link = "https://doi.org/10.0000/0000000000000000"
    pdf_bytes = _pdf(_spaced_glyphs(link, 72, 700, loose=".:/", gap=1.6))
    doc = pypdfium2.PdfDocument(pdf_bytes)
    try:
        pdfium_text = doc[0].get_textpage().get_text_range()
    finally:
        doc.close()

    assert get_native_text_in_bbox(pdf_bytes, 0, _WHOLE_PAGE) == pdfium_text
    assert "doi.org" in pdfium_text


def test_glued_sentence_after_a_full_stop_still_splits():
    # Substitute Helvetica metrics differ by platform, particularly at "f".
    # Use a clear word gap here; the 1.6 pt boundary is covered separately.
    pdf_bytes = _pdf(_glyph_line("of toddler temperament. As a part", 72, 700, gap=2.9))

    assert get_native_text_in_bbox(pdf_bytes, 0, _WHOLE_PAGE) == "of toddler temperament. As a part"


@pytest.mark.parametrize(
    ("link", "loose"),
    [
        ("10.0000/S0000-0000(20)30183-5", ".:/-()"),
        ("first.last@uni-example.edu", ".@-"),
        ("https://example.org/abcde/?view_only=0123", ".:/?_="),
        ("10.0000/(SICI)1097-4571", "()"),
    ],
)
def test_loosely_set_dois_urls_and_addresses_stay_whole(link, loose):
    """url.sty stretches the space around - ( ) @ _ ? = as well as . : /."""
    pdf_bytes = _pdf(_spaced_glyphs(link, 72, 700, loose=loose, gap=1.6))
    doc = pypdfium2.PdfDocument(pdf_bytes)
    try:
        pdfium_text = doc[0].get_textpage().get_text_range()
    finally:
        doc.close()

    assert get_native_text_in_bbox(pdf_bytes, 0, _WHOLE_PAGE) == pdfium_text
    assert pdfium_text.replace(" ", "") == link


def test_link_on_the_next_line_leaves_the_words_above_alone():
    """A link run ends at the line end, so the address below does not glue "increased risk"."""
    content = _glyph_line("children are at increased risk", 72, _line_y(0), gap=1.6)
    content += _glyph_line("first.last@example.edu", 72, _line_y(1), gap=1.6)

    text = get_native_text_in_bbox(_pdf(content), 0, _WHOLE_PAGE)

    assert "children are at increased risk" in text
    assert "first.last@example.edu" in text


def _repair_line(
    text: str,
    gap: float = 3.0,
    *,
    space: float = 3.0,
    tall_bracket: bool = False,
    low_comma: bool = False,
) -> str:
    """Repair one 12 pt line of 6 pt wide glyphs with a printed *space* between its words.

    "|" is a generated line break at a 3 pt gap, "~" a *gap* in pt with nothing in it and "_"
    one with a generated space. What stands between two "^" is raised and smaller. "(" comes
    from a font with a taller box where *tall_bracket* is set, "," from one with a lower box
    where *low_comma* is. "`" is an accent that was merged into the letter before it.
    """
    records, glyphs, breaks, spaces, blank, x = [], [], set(), set(), set(), 72.0
    y0, y1 = 698.0, 710.0
    for ch in text:
        if ch == " ":
            records.append((ch, x + 1.5, 704.0, False))
            x += space
            continue
        if ch == "^":
            y0, y1 = (702.0, 712.0) if y1 == 710.0 else (698.0, 710.0)
            continue
        if ch == "`":
            blank.add(len(records))
            records.append(("", x, 704.0, False))
            continue
        if ch in "~_":
            if ch == "_":
                spaces.add(len(records))
                records.append((" ", x + gap / 2, 704.0, False))
            x += gap
            continue
        if ch == "|":
            breaks.update((len(records), len(records) + 1))
            records += [("\r", 0.0, 0.0, True), ("\n", 0.0, 0.0, True)]
            x += 3.0
            continue
        box = (x, 694.8, x + 6.0, 714.8) if tall_bracket and ch == "(" else (x, y0, x + 6.0, y1)
        if low_comma and ch == ",":
            box = (x, 699.0, x + 6.0, 706.7)
        glyphs.append((len(records), ch, box))
        records.append((ch, x + 3.0, 704.0, False))
        x += 6.0
    repaired = _repair_word_boundaries(records, glyphs, breaks, frozenset(blank), frozenset(spaces))
    return "".join(record[0] for record in repaired)


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("see Fig.|3 for", "see Fig. 3 for"),
        ("6-2-|Funding", "6-2- Funding"),
        ("10.0000/S0000-|0000", "10.0000/S0000-0000"),
        ("see|https://osf.io/abc", "see https://osf.io/abc"),
        ("at|10.0000/abc", "at 10.0000/abc"),
        ("mail|jane@uni.edu", "mail jane@uni.edu"),
    ],
)
def test_generated_break_at_a_word_gap_becomes_a_space_outside_links(line, expected):
    """A line break pdfium set at a word gap becomes a space, except inside a link."""
    assert _repair_line(line) == expected


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("10.0000/abc00001|23", "10.0000/abc0000123"),
        ("https://osf.io/ab|cde", "https://osf.io/abcde"),
        ("https://doi.|org/10.0000/x", "https://doi.org/10.0000/x"),
    ],
)
def test_generated_break_between_letters_inside_a_link_joins(line, expected):
    """A break pdfium set between two letters or digits of a DOI or URL is not a word gap."""
    assert _repair_line(line) == expected


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("patients~with~a~few", "patients with a few"),
        ("in~24~h,~then~100~μM", "in 24 h, then 100 μM"),
        ("in~95%~of~them~(see~Table~2)", "in 95% of them (see Table 2)"),
        ("M~agnetic", "Magnetic"),  # a capital before its small capitals
        ("a~pH~of~7,~see~a~rXiv", "a pH of 7, see arXiv"),
        ("G~(r) over the~(r)", "G(r) over the (r)"),
        ("R~E~S~U~L~T~S", "RESULTS"),
        ("SYSTEMAT~I~C", "SYSTEMATIC"),
        ("R~E~S~U~LT~S and", "RESULTS and"),  # "LT" is kerned
        ("THE~EFFECT~OF~ICE", "THE EFFECT OF ICE"),
        ("were matched~with~11~360~of~12~015~664.", "were matched with 11360 of 12015664."),
        ("(n=11~360)~and~p=0.000~12", "(n=11360) and p=0.00012"),
        ("in~2019~120~of~them~and~14~20", "in 2019 120 of them and 14 20"),
        ("when~I~was~there", "when I was there"),
        ("at~p~=~0.05~or~−~80", "at p=0.05 or−80"),  # the space around a sign
        ("see~data~at~https://osf.io/~abc", "see data at https://osf.io/abc"),
        ("（昭和~47）年~4~月に~Tokyo", "（昭和47）年4月にTokyo"),
    ],
)
def test_the_narrow_word_gaps_of_a_tight_line_get_a_space(line, expected):
    """At 1/12 of the line height, only a gap between two words or numbers counts."""
    assert _repair_line(line, gap=1.0) == expected


@pytest.mark.parametrize(
    ("line", "wide", "narrow"),
    [
        ("worsening of~symptoms in the group", "of symptoms", "ofsymptoms"),
        ("the standar~d deviation of the data", "standar d", "standard"),
        ("a sum of 20~19 cases in all", "20 19", "2019"),
        # A thin space beside a number or a sign is meant.
        ("in 95%~of them after 24~h", "95% of them after 24 h", "95% of them after 24 h"),
    ],
)
def test_a_word_gap_is_at_least_half_as_wide_as_the_spaces_of_the_line(line, wide, narrow):
    """Older PDFs set some letters 1/12 of the line height apart inside a word."""
    assert wide in _repair_line(line, gap=1.0, space=1.9)
    assert narrow in _repair_line(line, gap=1.0, space=3.0)


def test_a_letter_with_a_gap_behind_it_everywhere_ends_no_word():
    """One Word font sets every "e" so. A gap as wide as the line's spaces still parts words,
    and so does one on a line that lost spaces: there it stands behind the last letters."""
    line = "inde~pe~nde~nce of the~ir town"
    assert _repair_line(line, gap=1.2, space=2.2) == "independence of their town"
    assert _repair_line(line, gap=1.2, space=1.5) == "inde pe nde nce of the ir town"
    line = "sharp~drop~in~crop~yields~reported by the council"
    assert _repair_line(line, gap=1.2, space=2.2) == line.replace("~", " ")


@pytest.mark.parametrize("line", ["standar~d", "El~ectroni~c", "the standar~d"])
def test_a_line_with_too_few_spaces_to_compare_with_stays(line):
    assert _repair_line(line, gap=1.0, space=1.5) == line.replace("~", "")


@pytest.mark.parametrize(
    "link",
    [
        "10.1017/s0140525x03000104",
        "https://doi.org/10.1177/1745691620974769",
        "https://doi.org/10.1037/a0015631",
        "10.1016/s0093-934x(03)00041-7",
        "in 2019/20, as in 2016/17",
    ],
)
def test_no_space_goes_into_evenly_spaced_letters_beside_a_tight_slash(link):
    """MIT Press sets reference lines loosely, but "/" stands close to the next glyph."""
    line = re.sub(r"(?<=[^/ ])(?=[^ ])", "~", link)

    assert _repair_line(f"see {line} for more", gap=1.0, space=5.5) == f"see {link} for more"


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("Guangxu Su^1,~2^ and", "Guangxu Su1,2 and"),
        ("Ann Example^a,~b,~c^", "Ann Examplea,b,c"),
        ("was found.^12,~14–16^ It", "was found.12,14–16 It"),
        ("in Tables 1,~2", "in Tables 1, 2"),
        ("at 10^2^, 3,~4", "at 102, 3, 4"),
        ("Weibing Wang ^c,~d^", "Weibing Wang c,d"),
        ("one,~two ^c^", "one, two c"),
    ],
)
def test_a_list_of_raised_marks_stays_together(line, expected):
    """The gap behind a comma between raised marks is no word gap; on the line it is one."""
    assert _repair_line(line, gap=1.0) == expected


def test_a_raised_mark_need_not_reach_above_the_line():
    """In "Morano²,³" the marks end where the box of the letters does."""
    boxes = [(380.0, 620.9, 386.9, 633.1), (387.3, 625.8, 391.0, 633.0)]
    boxes += [(391.0, 625.8, 392.7, 633.0), (393.3, 625.8, 397.0, 633.0)]
    glyphs = [(index, ch, box) for index, (ch, box) in enumerate(zip("o2,3", boxes, strict=True))]

    assert _in_raised_list(glyphs, 2)
    glyphs[0] = (0, "(", boxes[0])  # a bracket from a taller font: "(x, t)"
    assert not _in_raised_list(glyphs, 2)


def test_a_number_behind_a_tall_bracket_is_not_raised():
    """ "(1, 192, 224)" lost the space behind its first comma and read as 1,192."""
    for tall in (False, True):
        assert _repair_line("size=(1,~192,~224)", 1.0, tall_bracket=tall) == "size=(1, 192, 224)"


@pytest.mark.parametrize("low_comma", [False, True])
@pytest.mark.parametrize(
    "line",
    [
        "(N = 14,_393) took part",
        "(N=14,_393) took part",
        "a total of 7,_440 pupils",
        "In group B, 2,_576 pupils",
        "costs of $3,_194 a year",
        "a change of −1,_758.5 points",
        "M = 63,_477, SD = 176,_447, Min = 601",
        "N = 10,_898,_701 records",
        "in 1,_000,_000 draws of it",
        "(10,_000 draws each)",
        "B = 500, 1,_000",
        "N = 10,_500 pupils",
        "Zoé` and René` saw 1,_260 herons",
    ],
)
def test_the_thin_space_behind_a_comma_inside_a_number_is_no_word_gap(line, low_comma):
    """LaTeX sets a sixth of an em behind each comma of a formula, so N = 14,393 read as 14."""
    expected = line.replace("`", "")
    assert _repair_line(line, 2.0, low_comma=low_comma) == expected.replace("_", "")
    assert _repair_line(line, 3.0, low_comma=low_comma) == expected.replace("_", " ")


@pytest.mark.parametrize(
    "line",
    [
        "with F(1,_215) = 4.2",
        "from [2.5,_100] to",
        "for B ∈ {12,_106} we",
        "from [−2,_651] to",
        "in rows [12,_106] of",
        "in 12,_1043 rows",
        "in 26,_0297 rows",
        "of −5, −12,_106 each",
        "with n = 10,_30,_150 each",
        "with n = 110,_220,_330 each",
        "with 700,_350,_175 mg",
        "with n = 112,_150,_221,_330 each",
        "with n = 10,000,_100 each",
        "with n = 10,000,_100,000 each",
        "with n = 110,_221 and 330 each",
        "with n = 110,_221, or 330 each",
        "with n = 50,_100 each",
        "On T1,_231 adults came",
        "pages 13,_106–131 of",
        "items 026,_029 and",
        "at x = 0,_120 or",
        "(M = 0,_95% CI",
        "a gap of 2.5,_100 ms",
        "at n = 10,_20 we",
        "in 1987,_014 of",
        "in {10^–1^,_10^0^,_10^1^} each",
        "for n = 10^2^,_450 or more",
        "for n = 5,_10^2^ or more",
    ],
)
def test_the_thin_space_behind_a_comma_of_a_list_stays(line):
    assert _repair_line(line, 2.0) == line.replace("^", "").replace("_", " ")


@pytest.mark.parametrize("low_comma", [False, True])
def test_a_comma_as_far_from_the_next_digits_as_the_words_ends_a_number(low_comma):
    """A justified reference line can be as tight as a formula: "Front. Exam. 9, 743."."""
    line = "in Front. Exam. 9,_743. Doe and Roe"
    assert _repair_line(line, 2.0, space=2.2, low_comma=low_comma) == line.replace("_", " ")


def test_a_thin_space_that_is_printed_or_leads_back_stays():
    assert _repair_line("a_total_of_14, 393_pupils", space=2.0) == "a total of 14, 393 pupils"
    assert _repair_line("a total of 14,_393 pupils", -9.0) == "a total of 14, 393 pupils"


@pytest.mark.parametrize("missing", [None, 4, 7, 9])
def test_a_digit_without_a_box_leaves_the_space(missing):
    text = "of 14, 393"
    left = [72.0 + 6.0 * i - (5.0 if i > 6 else 0.0) for i in range(len(text))]
    records = [(ch, x, 704.0, False) for ch, x in zip(text, left, strict=True)]
    glyphs = [
        (i, ch, None if i == missing else (left[i], 698.0, left[i] + 5.5, 710.0))
        for i, ch in enumerate(text)
        if ch != " "
    ]
    repaired = _repair_word_boundaries(records, glyphs, set(), frozenset(), frozenset({2, 6}))
    expected = "of 14,393" if missing is None else text
    assert "".join(record[0] for record in repaired) == expected


def test_two_numbers_with_thin_spaces_are_not_read_as_one():
    line = "with n = 10,_000,_100,_000 each"
    assert _repair_line(line, 2.0) == "with n = 10, 000, 100,000 each"


def test_a_wide_comma_inside_a_number_gets_no_space():
    """Some fonts set the comma with a gap of its own, and pdfium puts no space there."""
    assert _repair_line("a total of 7,~440 pupils", 1.2) == "a total of 7,440 pupils"
    assert _repair_line("as in rows 7,~44 of it", 1.2) == "as in rows 7, 44 of it"


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("of~sex~to~greater", "of sex to greater"),
        ("in 3~weeks", "in 3 weeks"),
        ("BF1~0", "BF10"),
    ],
)
def test_a_still_narrower_gap_counts_only_before_a_small_letter(line, expected):
    assert _repair_line(line, gap=0.9) == expected
    assert _repair_line(line, gap=0.8) == line.replace("~", "")


def test_link_run_ends_at_a_bracket_after_punctuation():
    """The space in "[77] (http" is not part of the URL after it."""
    line = "analysis [77] (http://www.example.org/tool)"
    pdf_bytes = _pdf(_glyph_line(line, 72, 700, gap=1.6))

    assert get_native_text_in_bbox(pdf_bytes, 0, _WHOLE_PAGE) == line


def test_glued_word_gap_before_a_link_gets_a_space():
    line = "available at https://osf.io/abc"
    pdf_bytes = _pdf(_glyph_line(line, 72, 700, gap=1.6))

    assert get_native_text_in_bbox(pdf_bytes, 0, _WHOLE_PAGE) == line


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("データ検~索", "データ検索"),
        ("果情|報", "果情報"),
        ("see~Fig", "see Fig"),
        ("検索~。次", "検索。次"),
        ("検索。~次", "検索。次"),
        ("日本~Japan", "日本 Japan"),
        ("Japan~日本", "Japan 日本"),
    ],
)
def test_no_space_goes_between_two_cjk_glyphs(line, expected):
    """Japanese and Chinese set no spaces between words."""
    assert _repair_line(line) == expected


@pytest.mark.parametrize("spacing", [1.2, 1.3])
def test_letters_set_apart_keep_their_words(spacing):
    """pdfium took some of these gaps for spaces: "School s of the l ittle town"."""
    for text in ("Schools of the little town", "In 2019 we saw 4711 pupils"):
        pdf_bytes = _pdf(_letter_spaced(text, 72, 700, spacing=spacing))
        assert get_native_text_in_bbox(pdf_bytes, 0, _WHOLE_PAGE) == text


def _without_false_spaces(line: str, gap: float) -> str:
    """Set the letters of the line *gap* apart. "_" is a space that pdfium put into a gap half as
    wide again, " " is one in a gap twice as wide, between two words, and "~" is one of the file."""
    glyphs, spaced, generated, x, y = [], [], set(), 72.0, 698.0
    for index, ch in enumerate(line):
        if ch == "\n":
            x, y = 72.0, y - 14.0
        elif ch in "_ ":
            generated.add(index)
            spaced.append(len(glyphs) - 1)
            x += gap if ch == " " else gap / 2
        elif ch != "~":
            glyphs.append((index, ch, (x, y, x + 6.0, y + 12.0)))
            x += 6.0 + gap
    inside = _spaces_inside_words(glyphs, spaced, frozenset(generated))
    return "".join(ch for index, ch in enumerate(line) if index not in inside)


@pytest.mark.parametrize(
    ("line", "gap", "expected"),
    [
        ("DATA AVA_I_LA_BI_LITY STATE_MENT", 1.0, "DATA AVAILABILITY STATEMENT"),
        ("in 20_19 we s_aw 4_711 of them", 1.0, "in 2019 we saw 4711 of them"),
        ("Doe_, John_-Paul and (_Mary) Roe", 1.0, "Doe, John-Paul and (Mary) Roe"),
        ("HER_2 of (n_=_20_) with 10._1", 1.0, "HER2 of (n=20) with 10.1"),
        ("我们_研究了_这个_小镇的_学校", 1.0, "我们研究了这个小镇的学校"),
        ("घर_पर बरतन_रखकर_गए?", 1.0, "घर_पर बरतन_रखकर_गए?"),
        ("كتب_الولد_رسالة", 1.0, "كتب_الولد_رسالة"),
        ("(הילד_כתב_מכתב", 1.0, "(הילד_כתב_מכתב"),
        ("បង_មក_រក_ផល_ផង", 1.0, "បង_មក_រក_ផល_ផង"),
        ("school_s", 1.0, "schools"),
        ("to_wns", 1.0, "towns"),
        ("to_wn", 1.0, "to_wn"),  # too few letters to tell
        ("a to wn", 1.0, "a to wn"),  # half of the gaps are wide
        ("ABS_TRACT", 2.4, "ABSTRACT"),
        # The marks of a scale.
        ("1 2 3 4 5 6 7", 1.3, "1 2 3 4 5 6 7"),
        ("Grade 1 2 3 4 5 6 7", 1.0, "Grade 1 2 3 4 5 6 7"),
        ("t_he\nold town", 1.0, "t_he\nold town"),  # those of another line say nothing
        ("a_=_1 b_=_2", 1.0, "a_=_1 b_=_2"),  # the signs of a formula stand apart anyway
        ("the schools_of the town", 0.0, "the schools_of the town"),  # not set apart
        ("of t_he~old town", 1.0, "of the~old town"),  # the author typed this one
        ("the sch_ools\nof the town", 1.0, "the schools\nof the town"),
    ],
)
def test_only_the_spaces_inside_a_word_are_false(line, gap, expected):
    assert _without_false_spaces(line, gap) == (expected or line)


def test_a_mark_that_steps_back_begins_no_new_line():
    """An accent can stand further left than its letter, or a raised number than a full stop."""
    text = zip("na´b", (80.0, 86.0, 85.0, 96.0), strict=True)
    records = _IndexedRecords([(ch, x, 704.0, False) for ch, x in text])
    assert _reconstruct_text_from_records(records, 70.0, 680.0, 90.0, 710.0) == "na´"


def test_a_new_line_begins_after_a_space_outside_the_box():
    """pdfium read on without a line break, and the space at the end of the line is wider
    than the box, so the last and the first word ran together."""
    first = [("a", 80.0, 704.0, False), ("b", 86.0, 704.0, False), (" ", 101.0, 704.0, False)]
    second = [("c", 80.0, 692.0, False), ("d", 86.0, 692.0, False)]
    records = _IndexedRecords([*first, *second])
    assert _reconstruct_text_from_records(records, 70.0, 680.0, 100.0, 710.0) == "ab\r\ncd"
    styled = styled_text_in_box(records, {(80.0, 692.0): ITALIC}, 70.0, 680.0, 100.0, 710.0)
    assert styled == "ab\n<i>c</i>d"
    # A hyphen joins the two parts itself.
    hyphen = [("a", 80.0, 704.0, False), ("\x02", 86.0, 704.0, False), *first[2:]]
    records = _IndexedRecords([*hyphen, *second])
    assert _reconstruct_text_from_records(records, 70.0, 680.0, 100.0, 710.0) == "a\x02cd"
    # Further right on the same line the space is one of the box beside it.
    beside = _IndexedRecords([*first, ("c", 92.0, 704.0, False)])
    assert _reconstruct_text_from_records(beside, 70.0, 680.0, 100.0, 710.0) == "abc"
