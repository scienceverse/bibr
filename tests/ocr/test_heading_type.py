"""The type a heading is set in, read from the PDF text layer."""

import ctypes
import io

import pypdfium2
import pypdfium2.raw as pdfium_raw
import pytest

from bibr.ocr.char_styles import dominant_type, font_name_style, font_weight
from bibr.ocr.native_text import fill_font_metadata
from bibr.ocr.pdf_inspection import inspect_pdf

PAGE = 400.0


def _pdf(*texts: tuple[str, bytes, float, float, float], middle: float | None = None) -> bytes:
    """One page; each text is (words, standard font, size, scale, baseline).

    It starts at 40 pt, or has its middle at *middle*."""
    doc = pypdfium2.PdfDocument.new()
    page = doc.new_page(PAGE, PAGE)
    for words, font_name, size, scale, baseline in texts:
        font = pdfium_raw.FPDFText_LoadStandardFont(doc.raw, font_name)
        text = pdfium_raw.FPDFPageObj_CreateTextObj(doc.raw, font, ctypes.c_float(size))
        encoded = (words + "\0").encode("utf-16-le")
        wide = ctypes.cast(ctypes.c_char_p(encoded), ctypes.POINTER(ctypes.c_ushort))
        pdfium_raw.FPDFText_SetText(text, wide)
        left = 40.0
        if middle is not None:
            bounds = [ctypes.c_float() for _ in range(4)]
            pdfium_raw.FPDFPageObj_GetBounds(text, *bounds)
            left = middle - scale * (bounds[0].value + bounds[2].value) / 2
        pdfium_raw.FPDFPageObj_Transform(text, scale, 0, 0, scale, left, baseline)
        pdfium_raw.FPDFPage_InsertObject(page.raw, text)
    pdfium_raw.FPDFPage_GenerateContent(page.raw)
    page.close()
    out = io.BytesIO()
    doc.save(out)
    doc.close()
    return out.getvalue()


def _type(pdf: bytes, box: tuple[float, float, float, float]) -> tuple[float, int, bool] | None:
    doc = pypdfium2.PdfDocument(pdf)
    page = doc[0]
    textpage = page.get_textpage()
    boxes = [textpage.get_charbox(index) for index in range(textpage.count_chars())]
    try:
        return dominant_type(textpage, box, boxes)
    finally:
        textpage.close()
        page.close()
        doc.close()


@pytest.mark.parametrize(
    ("name", "weight"),
    [
        ("Times-Roman", 4),
        ("KreteBook-Regular", 4),
        ("HelveticaNeue-Medium", 5),
        ("MyriadPro-Semibold", 6),
        ("ABCDEF+MyriadPro-SemiboldIt", 6),
        ("MyriadPro-Bold", 7),
        ("HelveticaNeueLTStd-Bd", 7),
        ("HelveticaNeue-Heavy", 8),
        ("RotisSansSerifStd-ExtraBold", 8),
        ("AxiaBlack-Regular", 8),
    ],
)
def test_the_name_of_a_font_gives_its_weight(name: str, weight: int):
    assert font_weight(name, font_name_style(name)) == weight


def test_the_size_is_the_printed_one():
    """The same 14 pt, once in the font size and once in the matrix."""
    for size, scale in ((14.0, 1.0), (1.0, 14.0), (7.0, 2.0)):
        pdf = _pdf(("Methods", b"Helvetica-Bold", size, scale, 200))
        assert _type(pdf, (30, 190, 370, 215)) == (14.0, 7, True)


def test_only_the_letters_in_the_box_count():
    pdf = _pdf(
        ("This is the last line of the paragraph before", b"Times-Roman", 9, 1, 230),
        ("Participants", b"Helvetica-BoldOblique", 12, 1, 205),
        ("This is the first line of the paragraph after", b"Times-Roman", 9, 1, 185),
    )
    assert _type(pdf, (30, 200, 370, 220)) == (12.0, 7, False)
    assert _type(pdf, (30, 20, 370, 60)) is None


def test_a_heading_with_one_word_in_italics_is_upright():
    pdf = _pdf(
        ("Effects of the treatment on", b"Helvetica-Bold", 12, 1, 205),
        ("E coli", b"Helvetica-BoldOblique", 12, 1, 190),
    )
    assert _type(pdf, (30, 185, 370, 220)) == (12.0, 7, True)


def test_headings_get_their_type_and_text_does_not():
    pdf = _pdf(("Methods", b"Helvetica-Bold", 14, 1, 200))
    regions = [
        {"label": label, "bbox_2d": [0, 400, 1000, 600], "content": ""}
        for label in ("paragraph_title", "text")
    ]
    fill_font_metadata(pdf, [regions])
    assert regions[0]["_print_style"] == (14.0, 7, True, False)
    assert "_print_style" not in regions[1]


HEADING = [("Method", b"Helvetica-Bold", 12, 1, 300)]
# Left, top, right and bottom in thousandths of the page: from 40 to 360 pt.
BOX = [100, 215, 900, 260]
TEXT = [100, 300, 900, 400]


def _is_centred(pdf: bytes, *texts: list[int], heading: list[int] = BOX) -> bool:
    regions = [{"label": "paragraph_title", "bbox_2d": heading, "content": ""}]
    regions += [{"label": "text", "bbox_2d": box, "content": ""} for box in texts]
    fill_font_metadata(pdf, [regions])
    return regions[0]["_print_style"][3]


def test_a_heading_in_the_middle_of_its_column_is_centred():
    assert _is_centred(_pdf(*HEADING, middle=200), TEXT)
    assert not _is_centred(_pdf(*HEADING), TEXT)
    # Centred with a paragraph indent in front of it, as Word does.
    assert _is_centred(_pdf(*HEADING, middle=212), TEXT)
    # Indented.
    assert not _is_centred(_pdf(*HEADING, middle=90), TEXT)
    # The column of the text above counts where nothing follows.
    assert _is_centred(_pdf(*HEADING, middle=200), [100, 50, 900, 150])


def test_every_line_of_a_centred_heading_is_in_the_middle():
    long = (
        "Effects of the treatment on the recall of the words and",
        b"Helvetica-Bold",
        12,
        1,
        307,
    )
    short = ("pictures", b"Helvetica-Bold", 12, 1, 293)
    assert _is_centred(_pdf(long, short, middle=200), TEXT)
    assert not _is_centred(_pdf(long, short), TEXT)
    # A line that fills its column can be either.
    assert not _is_centred(_pdf(long), TEXT)


def test_the_column_is_that_of_the_next_text_of_two_lines():
    pdf = _pdf(*HEADING, middle=200)
    assert not _is_centred(pdf)
    line = [100, 270, 600, 290]
    assert not _is_centred(pdf, line)
    assert _is_centred(pdf, line, TEXT)
    # In the first of two columns, with a note over both of them at the foot.
    pdf = _pdf(*HEADING, middle=105)
    assert _is_centred(pdf, [50, 300, 475, 500], [50, 800, 950, 900])


def test_a_heading_at_the_left_of_the_second_column_is_not_centred():
    """It stands near the middle of the page, and of the abstract over both columns."""
    pdf = _pdf(*HEADING, middle=235)
    assert not _is_centred(pdf, TEXT[:1] + [40, 900, 180], [530, 300, 900, 600])


def test_a_line_number_in_the_margin_is_no_part_of_the_heading():
    # One line: the number at 40 pt, the heading behind a wide gap.
    line = "182" + " " * 41 + "Method" + " " * 41
    assert _is_centred(_pdf((line, b"Helvetica-Bold", 12, 1, 300), middle=200), TEXT)


def test_a_short_line_of_text_gets_its_type_too():
    """The layout can call "Experiment 1" a text; a paragraph needs no type."""
    pdf = _pdf(("Experiment 1", b"Helvetica", 12, 1, 300))
    regions = [
        {"label": "text", "bbox_2d": box, "content": ""} for box in (BOX, [100, 200, 900, 400])
    ]
    fill_font_metadata(pdf, [regions])
    assert regions[0]["_print_style"] == (12.0, 4, True, False)
    assert "_print_style" not in regions[1]


def _with_a_picture(pdf: bytes, side: float) -> bytes:
    """The page with a picture of *side* points on it."""
    doc = pypdfium2.PdfDocument(pdf)
    page = doc[0]
    image = pypdfium2.PdfImage.new(doc)
    image.set_bitmap(pypdfium2.PdfBitmap.new_native(8, 8, pdfium_raw.FPDFBitmap_BGRx))
    image.set_matrix(pypdfium2.PdfMatrix().scale(side, side))
    page.insert_obj(image)
    page.gen_content()
    page.close()
    out = io.BytesIO()
    doc.save(out)
    doc.close()
    return out.getvalue()


@pytest.mark.parametrize(("side", "style"), [(100, (14.0, 7, True, False)), (PAGE, None)])
def test_the_sizes_an_ocr_engine_guessed_are_no_type(side: float, style):
    """A scan can hold the recognised text in letters of many sizes."""
    pdf = _with_a_picture(_pdf(("Methods", b"Helvetica-Bold", 14, 1, 200)), side)
    region = {"label": "paragraph_title", "bbox_2d": [0, 400, 1000, 600], "content": ""}
    pages = inspect_pdf(
        pdf,
        [[region]],
        fill_native_text=True,
        include_outline=False,
        include_ref_geometry=False,
        min_chars=3,
        min_printable_ratio=0.85,
        reject_invisible_text_layer=True,
    ).layout_results
    assert pages[0][0].get("_print_style") == style
