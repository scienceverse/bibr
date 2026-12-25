"""The envelope that some publishers draw beside the corresponding author's name."""

import pytest

from tests.extract.pdf_builder import Page, TextRun, build_pdf

# The frame of the envelope and the four triangles between its folds.
_ENVELOPE = """
0 0 m 8 0 l 8 6 l 0 6 l h
0.4 5.6 m 7.6 5.6 l 4 2.6 l h
0.3 5.3 m 0.3 0.7 l 2.8 3 l h
7.7 5.3 m 7.7 0.7 l 5.2 3 l h
0.5 0.4 m 7.5 0.4 l 4 2.2 l h
f"""
_BOX = "0 0 m 8 0 l 8 6 l 0 6 l h f"


def _drawn(shape, x, y):
    return f"q 1 0 0 1 {x} {y} cm {shape} Q"


# Five outlines like the envelope's, but with many more corners, as letters have.
_CURLS = " ".join(
    f"{x} 0 m " + " ".join(f"{x + n % 2} {n / 5:g} l" for n in range(1, 31)) + " h"
    for x in (0, 1.75, 3.5, 5.25, 7)
)


def _marked_regions(*drawings, page=0, pages=1):
    """Which of two footnotes, "Ada Kell ..." above "Bea Moss ...", has an envelope."""
    from bibr.ocr.pdf_inspection import inspect_pdf

    runs = [TextRun(62, 104, "Ada Kell ada@west.edu"), TextRun(62, 74, "Bea Moss bea@west.edu")]
    layout = [
        {"label": "footnote", "bbox_2d": [103, top, 300, top + 20], "content": ""}
        for top in (855, 893)
    ]
    layout.append({"label": "text", "bbox_2d": None, "content": ""})
    result = inspect_pdf(
        build_pdf([Page(runs, drawings=list(drawings) if n == page else []) for n in range(pages)]),
        [[dict(region) for region in layout] for _ in range(pages)],
        fill_native_text=True,
        include_outline=False,
        include_ref_geometry=False,
        min_chars=1,
        min_printable_ratio=0.5,
    )
    regions = result.layout_results[page][:2]
    assert [r["content"].split()[0] for r in regions] == ["Ada", "Bea"]
    return [bool(region.get("_envelope")) for region in regions]


def test_a_drawn_envelope_marks_the_footnote_it_opens():
    assert _marked_regions(_drawn(_ENVELOPE, 51, 104)) == [True, False]
    assert _marked_regions(_drawn(_ENVELOPE, 51, 104), _drawn(_ENVELOPE, 51, 74)) == [True, True]
    # The list of all authors stands on the last page. Between that and the first page nothing
    # is looked for.
    assert _marked_regions(_drawn(_ENVELOPE, 51, 74), page=0, pages=3) == [False, True]
    assert _marked_regions(_drawn(_ENVELOPE, 51, 74), page=2, pages=3) == [False, True]
    assert _marked_regions(_drawn(_ENVELOPE, 51, 74), page=1, pages=3) == [False, False]


@pytest.mark.parametrize(
    "drawing",
    [
        _drawn(_BOX, 51, 104),
        _drawn(_ENVELOPE, 200, 104),  # behind the address
        _drawn(_ENVELOPE, 51, 140),  # beside another line
        f"q 6 0 0 6 10 88 cm {_ENVELOPE} Q",  # a picture
        f"q 1 0 0 1.5 51 102 cm {_ENVELOPE} Q",  # higher than wide
        _drawn(f"{_CURLS} f", 51, 104),
    ],
)
def test_another_drawing_marks_no_footnote(drawing):
    assert _marked_regions(drawing) == [False, False]
