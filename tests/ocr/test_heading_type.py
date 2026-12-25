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


def _pdf(*texts: tuple[str, bytes, float, float, float]) -> bytes:
    """One page; each text is (words, standard font, size, scale, baseline)."""
    doc = pypdfium2.PdfDocument.new()
    page = doc.new_page(PAGE, PAGE)
    for words, font_name, size, scale, baseline in texts:
        font = pdfium_raw.FPDFText_LoadStandardFont(doc.raw, font_name)
        text = pdfium_raw.FPDFPageObj_CreateTextObj(doc.raw, font, ctypes.c_float(size))
        encoded = (words + "\0").encode("utf-16-le")
        wide = ctypes.cast(ctypes.c_char_p(encoded), ctypes.POINTER(ctypes.c_ushort))
        pdfium_raw.FPDFText_SetText(text, wide)
        pdfium_raw.FPDFPageObj_Transform(text, scale, 0, 0, scale, 40, baseline)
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
    assert regions[0]["_print_style"] == (14.0, 7, True)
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


@pytest.mark.parametrize(("side", "style"), [(100, (14.0, 7, True)), (PAGE, None)])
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
