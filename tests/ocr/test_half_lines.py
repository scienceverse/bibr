"""Half a line of the next reference at the edge of a box, which the OCR model completes."""

from __future__ import annotations

import pytest

from bibr.ocr.half_lines import drop_half_lines
from bibr.pipeline.stages.ocr import _postprocess_ocr_regions

FIRST = (
    "22. Muster A, Example B. A system for boats. Boats Today. 2005;25(6):609–19. PMID: 11122233"
)
SECOND = "23. Muster O, Holger M. Lakes: a review and a new definition. Lakes. 2020;90:102098."
THIRD = "24. Quint E, Example C. Rafts as a network. Rafts. 2018;39:12–20."
PLAIN = (
    "Muster, A. (2005). A system for boats. Boats, 25, 609–619. https://doi.org/10.1000/boats.609"
)
NEXT = "Example, C. (2018). Rafts as a network. Rafts, 39, 12–20."


def _box(top: int, bottom: int, *lines: str, left: int = 100, right: int = 900, **more) -> dict:
    return {
        "native_label": "reference_content",
        "bbox_2d": [left, top, right, bottom],
        "content": "\n".join(lines),
        **more,
    }


def _read(*boxes: dict) -> list[str]:
    page = list(boxes)
    drop_half_lines(page)
    return [box["content"] for box in page]


def test_the_box_of_a_reference_reaches_into_the_next_one():
    made_up = "23. Muster O, Halzmann M, Lankhuizen M. A system failure"
    looped = (
        "24. Quist E, N. M. M. M. M. M. M. M. M. M. M. M. M. M. M. M. M. M. M. M. M. M. M. M. M. M."
    )
    boxes = (_box(100, 140, FIRST, made_up), _box(131, 170, SECOND, looped), _box(162, 190, THIRD))
    assert _read(*boxes) == [FIRST, SECOND, THIRD]


@pytest.mark.parametrize(
    "made_up",
    [
        "Today. 2003;23(6):600–10. PMID: 11124455",
        "PMID: 11122238",
        "22. Muster A, Example B. A system for goats.",
    ],
)
def test_a_box_begins_with_the_end_of_the_numbered_reference_before(made_up):
    assert _read(_box(100, 140, FIRST), _box(133, 170, made_up, SECOND)) == [FIRST, SECOND]


@pytest.mark.parametrize(
    "made_up",
    [
        "https://doi.org/10.1080/0000000.609",
        "doi.org/10.1000/boots.619",
        "609–619. https://doi.org/10.1000/00000",
        "& Boats, 25, 609–619.",
        "boats. Boats, 25, 600.",
    ],
)
def test_a_box_begins_with_the_end_of_the_reference_before(made_up):
    assert _read(_box(100, 140, PLAIN), _box(133, 170, made_up, NEXT)) == [PLAIN, NEXT]


@pytest.mark.parametrize(
    ("upper", "lower"),
    [
        # The end of a reference that the upper box lacks.
        (
            _box(100, 140, "22. Muster A, Example B. A system"),
            _box(136, 170, "Rafts. 2018.", SECOND),
        ),
        (_box(100, 140, PLAIN), _box(136, 170, "39, 12–20.", NEXT)),
        # It goes on in the next column, or on lines that do not overlap.
        (_box(100, 900, PLAIN, right=480), _box(90, 170, "10.1000/boats.609", NEXT, left=520)),
        (_box(100, 140, PLAIN), _box(141, 170, "https://doi.org/10.1000/boats.609", NEXT)),
        # Boxes that share whole lines.
        (_box(100, 140, FIRST, SECOND), _box(110, 170, SECOND, THIRD)),
        # Two references by one author.
        (
            _box(100, 140, "van den Muster, A. (2005). Boats."),
            _box(133, 170, "van den Muster, A. (2006).", NEXT),
        ),
        (_box(100, 140, PLAIN), _box(133, 170, PLAIN.replace("2005", "2006"), NEXT)),
        # A box of several references may end with a whole one.
        (_box(100, 140, "21. Quint E. Seas.", FIRST, SECOND), _box(133, 170, SECOND, THIRD)),
        # Nothing would be left.
        (_box(100, 140, SECOND), _box(133, 170, SECOND)),
        (_box(100, 140, PLAIN), _box(133, 170, "https://doi.org/10.1000/boats.609")),
    ],
)
def test_nothing_else_is_taken_out(upper, lower):
    before = [upper["content"], lower["content"]]
    assert _read(upper, lower) == before


def test_only_text_of_the_ocr_model_is_changed():
    made_up = "https://doi.org/10.1080/0000000.609"
    for more in ({"_native_text_used": True}, {"native_label": "text"}):
        boxes = (_box(100, 140, PLAIN, **more), _box(133, 170, made_up, NEXT, **more))
        assert _read(*boxes) == [PLAIN, f"{made_up}\n{NEXT}"]


def test_the_ocr_stage_takes_half_lines_out():
    page = [
        _box(100, 140, FIRST, "23. Muster O, Halzmann M.", label="reference_content"),
        _box(133, 170, SECOND, label="reference_content"),
    ]
    [read] = _postprocess_ocr_regions([page])
    assert [region["content"] for region in read] == [FIRST, SECOND]
