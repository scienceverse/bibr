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
BOLD, OBLIQUE = b"Helvetica-Bold", b"Helvetica-Oblique"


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


def _is_centred(
    pdf: bytes, *texts: list[int], heading: list[int] = BOX, label: str = "text"
) -> bool | None:
    regions = [{"label": "paragraph_title", "bbox_2d": heading, "content": ""}]
    regions += [{"label": label, "bbox_2d": box, "content": ""} for box in texts]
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


@pytest.mark.parametrize("label", ["abstract", "reference", "reference_content"])
def test_the_abstract_and_the_references_show_the_column_too(label: str):
    assert _is_centred(_pdf(*HEADING, middle=200), TEXT, label=label)
    assert not _is_centred(_pdf(*HEADING, middle=200), TEXT, label="table")


def test_a_heading_on_a_turned_page_is_not_centred():
    """Its letters stand one above the other in the file, beside those of the next column."""
    doc = pypdfium2.PdfDocument(
        _pdf(*[(c, BOLD, 12, 1, 200 + 8 * k) for k, c in enumerate("CRAM")])
    )
    doc[0].set_rotation(90)
    out = io.BytesIO()
    doc.save(out)
    doc.close()
    # Turned: the heading at the top, 45 pt from the left edge, the text around it.
    regions = [{"label": "paragraph_title", "bbox_2d": [490, 90, 600, 140], "content": ""}]
    regions += [{"label": "text", "bbox_2d": [50, 20, 400, 200], "content": ""}]
    fill_font_metadata(out.getvalue(), [regions])
    assert regions[0]["_print_style"] == (12.0, 7, True, False)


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
    assert _is_centred(_pdf(long), TEXT) is None
    assert _is_centred(_pdf(short), TEXT) is False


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


@pytest.mark.parametrize("label", ["text", "content", "header", "footer"])
def test_a_short_line_of_text_gets_its_type_too(label: str):
    """The layout can call "Experiment 1" a text or a running head; a paragraph needs no type."""
    pdf = _pdf(("Experiment 1", b"Helvetica", 12, 1, 300))
    regions = [
        {"label": label, "bbox_2d": box, "content": ""} for box in (BOX, [100, 200, 900, 400])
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
    (region,) = _inspect(pdf, [0, 400, 1000, 600])
    assert region.get("_print_style") == style


def _inspect(pdf: bytes, *headings: list[int]) -> list[dict]:
    """The regions of the page after its text is read."""
    regions = [{"label": "paragraph_title", "bbox_2d": box, "content": ""} for box in headings]
    return inspect_pdf(
        pdf,
        [regions],
        fill_native_text=True,
        include_outline=False,
        include_ref_geometry=False,
        min_chars=3,
        min_printable_ratio=0.85,
        reject_invisible_text_layer=True,
    ).layout_results[0]


TWO_LINES = [50, 430, 950, 530]


@pytest.mark.parametrize(
    ("above", "below"),
    [
        ("MATERIAL AND METHODS", "Study site"),
        ("2 | METHODS", "2.1 | Participants"),
        ("Results", "3.1 Main effects"),
    ],
)
def test_a_part_and_its_first_subsection_in_one_box_are_two_headings(above: str, below: str):
    pdf = _pdf((above, BOLD, 12, 1, 212), (below, OBLIQUE, 11, 1, 196))
    first, second, after = _inspect(pdf, TWO_LINES, [50, 700, 950, 760])
    assert (first["content"], first["_print_style"]) == (above, (12.0, 7, True, False))
    assert (second["content"], second["_print_style"]) == (below, (11.0, 4, False, False))
    assert first["bbox_2d"][3] == second["bbox_2d"][1]
    assert after["bbox_2d"] == [50, 700, 950, 760]


def test_a_subsection_with_a_box_of_its_own_is_printed_once():
    pdf = _pdf(("METHODS", BOLD, 12, 1, 212), ("Study site", OBLIQUE, 11, 1, 196))
    regions = _inspect(pdf, TWO_LINES, [90, 484, 400, 524])
    assert [region["content"] for region in regions] == ["METHODS", "Study site"]


def test_a_heading_in_the_other_column_is_not_the_subsection():
    pdf = _pdf(("METHODS", BOLD, 12, 1, 212), ("Study site", OBLIQUE, 11, 1, 196))
    regions = _inspect(pdf, [50, 430, 475, 530], [525, 484, 950, 524])
    assert [region["content"] for region in regions] == ["METHODS", "Study site", ""]


def test_a_box_that_holds_one_line_of_the_subsection_costs_no_word():
    lines = [("METHODS", BOLD, 12, 1, 218), ("Study site and", OBLIQUE, 11, 1, 204)]
    pdf = _pdf(*lines, ("participants", OBLIQUE, 11, 1, 190))
    first, second, _ = _inspect(pdf, [50, 430, 950, 550], [90, 470, 500, 506])
    assert (first["content"], second["content"].split()) == (
        "METHODS",
        ["Study", "site", "and", "participants"],
    )


@pytest.mark.parametrize(
    ("above", "font", "size"),
    [
        ("METHODS", BOLD, 12),  # capitals
        ("Methods", BOLD, 11),
        ("Methods", b"Helvetica", 12),
        ("Methods", b"Helvetica-BoldOblique", 12),
    ],
)
def test_one_difference_in_type_tells_the_two_apart(above: str, font: bytes, size: int):
    pdf = _pdf((above, BOLD, 12, 1, 212), ("Study site", font, size, 1, 196))
    assert [region["content"] for region in _inspect(pdf, TWO_LINES)] == [above, "Study site"]


def test_a_smaller_line_below_a_topic_is_a_heading_of_its_own():
    pdf = _pdf(("Effects on mice", BOLD, 12, 1, 212), ("Study site", BOLD, 10, 1, 196))
    assert [region["content"] for region in _inspect(pdf, TWO_LINES)] == [
        "Effects on mice",
        "Study site",
    ]


@pytest.mark.parametrize(
    ("below", "size"),
    [
        ("Study site", 11),  # nearly as large
        ("Study site", 8),  # a line of small print
        ("in the study site", 10),
        ("None.", 10),
    ],
)
def test_other_smaller_lines_below_a_topic_stay_in_its_box(below: str, size: int):
    pdf = _pdf(("Effects on mice", BOLD, 12, 1, 212), (below, BOLD, size, 1, 196))
    (region,) = _inspect(pdf, TWO_LINES)
    assert region["bbox_2d"] == TWO_LINES


@pytest.mark.parametrize(
    ("above", "below", "font"),
    [
        ("Materials and", "Methods", BOLD),
        ("Results", "and discussion", OBLIQUE),
        # In one type, the layout is right more often than not.
        ("Discussion", "Limitations", BOLD),
        ("Effects on mice", "Study site", OBLIQUE),
    ],
)
def test_other_headings_of_two_lines_stay_one(above: str, below: str, font: bytes):
    pdf = _pdf((above, BOLD, 12, 1, 212), (below, font, 12, 1, 196))
    (region,) = _inspect(pdf, TWO_LINES)
    assert region["bbox_2d"] == TWO_LINES


# A box of a text, from 40 to 360 pt and from 190 to 230 pt.
WHOLE = [100, 425, 900, 525]
BELOW = ("There was no funding for this study.", b"Helvetica", 10, 1, 200)


def _first_lines(
    *texts: tuple,
    box: list[int] = WHOLE,
    label: str = "text",
    turn: int = 0,
    middle: float | None = None,
    picture: float = 0,
):
    pdf = _pdf(*texts, middle=middle)
    doc = pypdfium2.PdfDocument(_with_a_picture(pdf, picture) if picture else pdf)
    doc[0].set_rotation(turn)
    out = io.BytesIO()
    doc.save(out)
    doc.close()
    regions = [{"label": label, "task_type": "text", "bbox_2d": box, "content": ""}]
    (region,) = inspect_pdf(
        out.getvalue(),
        [regions],
        fill_native_text=True,
        include_outline=False,
        include_ref_geometry=False,
        min_chars=3,
        min_printable_ratio=0.85,
    ).layout_results[0]
    return region.get("_first_lines")


@pytest.mark.parametrize(
    ("font", "size", "style"),
    [
        (BOLD, 10, (10.0, 7, True, False)),
        (OBLIQUE, 12, (12.0, 4, False, False)),
        (b"Helvetica-BoldOblique", 11, (11.0, 7, False, False)),
    ],
)
def test_the_first_line_of_a_text_can_be_set_like_a_heading(font: bytes, size: int, style: tuple):
    *found, end = _first_lines(("Funding", font, size, 1, 215), BELOW)
    assert tuple(found) == style
    # It ends between the two lines, in thousandths of the page.
    assert 1000 * (PAGE - 215) / PAGE < end < 1000 * (PAGE - 207) / PAGE


def test_the_first_letter_can_stand_a_little_away_from_the_corner_of_the_box():
    assert _first_lines(("Funding", BOLD, 10, 1, 215), BELOW, box=[70, 410, 900, 525]) is not None


def test_a_first_line_can_be_centred():
    texts = [
        ("How well the pupils of the two schools remembered the texts", BOLD, 10, 1, 215),
        ("In the first week the pupils of the two schools read the text, and in", *BELOW[1:]),
        ("the second week they wrote down all the words that they remembered.", *BELOW[1:4], 188),
    ]
    assert _first_lines(*texts, box=[100, 425, 900, 560], middle=200)[3] is True


def test_so_can_the_first_two_lines():
    lines = [("Funding of the study", BOLD, 10, 1, 215), ("and of the schools", BOLD, 10, 1, 203)]
    *_, end = _first_lines(*lines, (*BELOW[:4], 191), box=[100, 425, 900, 545])
    assert 1000 * (PAGE - 203) / PAGE < end < 1000 * (PAGE - 196) / PAGE


@pytest.mark.parametrize(
    "texts",
    [
        [("Funding", b"Helvetica", 12, 1, 215), BELOW],  # larger letters alone
        [("Funding", BOLD, 10, 1, 215)],  # nothing below
        [("Funding", BOLD, 10, 1, 215), ("of the study", BOLD, 10, 1, 203)],
        # The heading goes on as text in the same line.
        [("Funding", BOLD, 10, 1, 215), ("." * 30 + "There was none.", b"Helvetica", 10, 1, 215)],
        [
            ("Funding of", BOLD, 10, 1, 215),
            ("the study", BOLD, 10, 1, 203),
            ("." * 30 + "There was none.", b"Helvetica", 10, 1, 203),
        ],
        [("There was none.", b"Helvetica", 10, 1, 215), ("Funding", BOLD, 10, 1, 203)],
        [("Funding", BOLD, 10, 1, 215), (*BELOW[:4], 170)],  # the text has a box of its own
    ],
)
def test_other_first_lines_are_not_measured(texts: list[tuple]):
    assert _first_lines(*texts) is None


def test_the_type_an_ocr_engine_guessed_is_none_of_a_first_line():
    lines = [("Funding", BOLD, 10, 1, 215), BELOW]
    assert _first_lines(*lines, picture=100) is not None
    assert _first_lines(*lines, picture=PAGE) is None


def test_only_the_text_of_an_upright_page_has_first_lines():
    lines = [("Funding", BOLD, 10, 1, 205), (*BELOW[:4], 190)]
    middle = [100, 450, 900, 550]
    assert _first_lines(*lines, box=middle) is not None
    assert _first_lines(*lines, box=middle, label="abstract") is None
    assert _first_lines(*lines, box=middle, turn=180) is None
