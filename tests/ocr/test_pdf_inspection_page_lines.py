"""The page lines and links the PDF inspection captures for the reference line stream."""

from __future__ import annotations

import io

import pypdfium2
import pytest

from bibr.config import GlobalSettings
from bibr.document import views
from bibr.document.rebuild import render_budget
from bibr.ocr.native_text import _normalized_bbox_to_pdf_points, _pdf_points_to_normalized_bbox
from bibr.ocr.pdf_inspection import _break_wrapped_lines, inspect_pdf
from bibr.ocr.text_layer import TextLayerStream
from tests.ocr.test_pdf_links import _pdf_with_links


def test_inspection_maps_links_into_the_layout_frame():
    pdf = _pdf_with_links([((10, 20, 110, 40), "https://doi.org/10.1234/abc.5")])
    inspection = inspect_pdf(
        pdf,
        [[]],
        fill_native_text=False,
        include_outline=False,
        include_ref_geometry=True,
        min_chars=10,
        min_printable_ratio=0.85,
    )

    assert inspection.uri_links == [
        {"page": 1, "bbox": [50.0, 800.0, 550.0, 900.0], "uri": "https://doi.org/10.1234/abc.5"}
    ]


def test_links_keep_the_pdf_page_number_under_a_page_slice():
    pdf = _pdf_with_links(
        [((10, 20, 110, 40), "https://doi.org/10.1234/abc.5")], blank_pages_before=1
    )
    inspection = inspect_pdf(
        pdf,
        [[]],
        page_indices=[1],
        fill_native_text=False,
        include_outline=False,
        include_ref_geometry=True,
        min_chars=10,
        min_printable_ratio=0.85,
    )

    # Region summaries number pages from the start of the PDF, not the slice.
    assert [link["page"] for link in inspection.uri_links] == [2]


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_point_to_layout_conversion_inverts_layout_to_point(rotation):
    crop_box = (12.0, 30.0, 612.0, 822.0)
    layout = (100.0, 200.0, 400.0, 260.0)
    points = _normalized_bbox_to_pdf_points(list(layout), crop_box, rotation)

    assert _pdf_points_to_normalized_bbox(points, crop_box, rotation) == pytest.approx(layout)


# A numbered list with a hanging indent, on a page of 200 x 160 points as shown.
_LIST_LINES = [
    ("References", 0),
    ("1 Adams P, Baker Q. First study of cardiac risk in adults.", 0),
    ("Circulation. 2020;141:10-20.", 6),
    ("2 Carter R, Dunn S. Second study of venous thrombosis.", 0),
    ("Lancet. 2021;397:30-40.", 6),
    ("3 Evans T, Fox U. Third study of pulmonary embolism.", 0),
    ("BMJ. 2022;376:50-60.", 6),
]


def _turned_page(rotation: int, *, drawn_for: int, lines=_LIST_LINES) -> bytes:
    """*lines* on a page under ``/Rotate``, upright when it is ``drawn_for`` that turn."""
    stream = ""
    for index, (text, indent) in enumerate(lines):
        x, y = 20 + indent, 140 - 12 * index
        placed = {
            0: f"1 0 0 1 {x} {y}",
            90: f"0 1 -1 0 {160 - y} {x}",
            180: f"-1 0 0 -1 {200 - x} {160 - y}",
            270: f"0 -1 1 0 {y} {200 - x}",
        }[drawn_for]
        stream += f"BT /F1 5 Tf {placed} Tm ({text}) Tj ET\n"
    document = pypdfium2.PdfDocument(_pdf_with_links([], stream=stream.encode()))
    page = document[0]
    page.set_mediabox(0, 0, *((160, 200) if drawn_for in (90, 270) else (200, 160)))
    page.set_rotation(rotation)
    buffer = io.BytesIO()
    document.save(buffer)
    document.close()
    return buffer.getvalue()


def _list_lines(rotation: int, *, drawn_for: int) -> tuple[list[dict], list[dict]]:
    inspection = inspect_pdf(
        _turned_page(rotation, drawn_for=drawn_for),
        [[]],
        fill_native_text=False,
        include_outline=False,
        include_ref_geometry=True,
        min_chars=10,
        min_printable_ratio=0.85,
        include_doc_layer=True,
        render_budget=render_budget(GlobalSettings()),
    )
    assert not inspection.component_errors
    # The document layer groups the same characters into the same lines.
    assert views.page_lines(inspection.document.page(0)) == inspection.page_lines
    return inspection.page_lines, inspection.reference_lines


@pytest.mark.parametrize("rotation", [90, 180, 270])
def test_lines_of_a_turned_page_have_the_geometry_the_reader_sees(rotation):
    upright_page, upright_references = _list_lines(0, drawn_for=0)
    page, references = _list_lines(rotation, drawn_for=rotation)

    assert [line["text"] for line in page] == [text for text, _ in _LIST_LINES]
    assert len(references) == len(_LIST_LINES) - 1
    for turned, upright in ((page, upright_page), (references, upright_references)):
        for line, expected in zip(turned, upright, strict=True):
            for key in ("x0", "y_top", "x1", "y_bottom", "font_size"):
                assert line[key] == pytest.approx(expected[key], abs=0.1), key
    for line, expected in zip(page, upright_page, strict=True):
        assert line["bbox"] == pytest.approx(expected["bbox"], abs=0.5)
        assert line["rotation"] == 0


# Not 270: there the text layer, which reads a page in its own frame, breaks its lines mid-word.
@pytest.mark.parametrize("rotation", [0, 90, 180])
def test_the_caption_of_a_turned_page_keeps_the_label_line_its_box_cuts_off(rotation):
    lines = [("Table 1", 0), ("Sleep of adults and children on work days.", 0)]
    stream = TextLayerStream([0])
    inspection = inspect_pdf(
        _turned_page(rotation, drawn_for=rotation, lines=lines),
        [[{"label": "table_title", "bbox_2d": [80.0, 140.0, 980.0, 220.0], "content": ""}]],
        fill_native_text=False,
        include_outline=False,
        include_ref_geometry=True,
        min_chars=10,
        min_printable_ratio=0.85,
        text_layer=stream,
    )

    ((caption,),) = stream.finish(inspection.layout_results).layout_results
    assert caption["content"].split() == " ".join(text for text, _ in lines).split()


def test_lines_shown_sideways_stay_whole():
    page, _ = _list_lines(90, drawn_for=0)

    assert sorted(line["text"] for line in page) == sorted(text for text, _ in _LIST_LINES)
    # The point geometry is still turned against the page as shown.
    assert {line["rotation"] for line in page} == {90}


def test_wrapped_line_joined_by_pdfium_is_broken_at_the_new_baseline():
    # "meta" + U+FFFE (the hyphen PDFium reads at a line end), then the next
    # printed line starting further left and lower, with no newline between.
    chars = [
        ("m", (500.0, 724.0, 509.0, 730.0)),
        ("e", (509.0, 724.0, 514.0, 730.0)),
        ("t", (514.0, 724.0, 517.0, 731.0)),
        ("a", (517.0, 724.0, 522.0, 730.0)),
        ("\ufffe", (522.0, 726.0, 525.0, 727.0)),
        ("a", (100.0, 696.0, 105.0, 702.0)),
        ("n", (105.0, 696.0, 111.0, 702.0)),
        ("x", (111.0, 694.0, 116.0, 702.0)),
        # A subscript sits lower but to the right: same line.
        ("2", (116.0, 692.0, 119.0, 697.0)),
    ]
    broken = _break_wrapped_lines(chars)

    assert "".join(char for char, _ in broken) == "meta-\nanx2"
