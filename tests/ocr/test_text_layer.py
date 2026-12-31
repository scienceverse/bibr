"""The text-layer OCR backend fills regions from the PDF text layer, page-gated.

Every PDF here is a fixture or hand-built (``tests/document/_pdfs.py``), and
the layouts are synthetic region boxes: no layout model, no OCR model.
"""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from bibr.ocr import registry
from bibr.ocr.text_layer import read_text_layer
from bibr.ocr.text_layer_quality import judge_page, lexical_profile
from bibr.ocr.text_layer_tables import build_table_html
from bibr.processing_warnings import WarningCode
from bibr.utils.inline_markup import SUP
from tests.document._pdfs import FIXTURES, PAGE_H, PAGE_W, SAMPLE_PAPER, PageSpec, build_pdf, text


@pytest.fixture(autouse=True)
def _no_ocr_model(monkeypatch):
    """Reading the text layer never creates an OCR backend."""

    def create(*_args, **_kwargs):
        raise AssertionError("the text-layer read must not create an OCR backend")

    monkeypatch.setattr(registry, "create", create)


def _box(x0: float, y0: float, x1: float, y1: float) -> list[float]:
    """PDF points (y up) to the 0..1000 layout space (y down)."""
    return [
        x0 / PAGE_W * 1000,
        (PAGE_H - y1) / PAGE_H * 1000,
        x1 / PAGE_W * 1000,
        (PAGE_H - y0) / PAGE_H * 1000,
    ]


def _region(label: str, box: list[float], task: str = "text") -> dict:
    return {"label": label, "task_type": task, "bbox_2d": box, "content": ""}


def _lines(lines: list[str], *, x: float = 72.0, top: float = 700.0, step: float = 14.0) -> bytes:
    return b"".join(text(line, x, top - step * k) for k, line in enumerate(lines))


def _paragraph_box(count: int, *, top: float = 700.0, step: float = 14.0) -> list[float]:
    return _box(60, top - step * (count - 1) - 6, 560, top + 14)


_PROSE = [
    "We measured the reading speed of the participants in the two groups and",
    "found that the effect of the training was larger than in the earlier work.",
    "The results show that the method is robust to the choice of the stimuli,",
    "and that it can be used with the samples that are common in the field.",
    "This is in line with the theory of the authors, but it is not a proof of",
    "the model, which was tested on a larger set of data from the same lab.",
]


def _caesar(line: str, shift: int = 3) -> str:
    def rot(ch: str) -> str:
        if "a" <= ch <= "z":
            return chr((ord(ch) - 97 + shift) % 26 + 97)
        if "A" <= ch <= "Z":
            return chr((ord(ch) - 65 + shift) % 26 + 65)
        return ch

    return "".join(rot(ch) for ch in line)


# --- Filling regions ---------------------------------------------------------


def _sample_paper_layout() -> list[list[dict]]:
    return [
        [
            _region("doc_title", [170, 70, 830, 124]),
            _region("text", [370, 132, 630, 152]),
            _region("paragraph_title", [98, 202, 185, 220]),
            _region("abstract", [98, 222, 902, 315]),
            _region("figure_title", [98, 595, 450, 612]),
            _region("table", [240, 616, 815, 725], task="table"),
            _region("image", [100, 730, 200, 740], task="skip"),
        ],
        [
            _region("paragraph_title", [98, 214, 210, 232]),
            _region("reference", [98, 234, 902, 560]),
        ],
    ]


def test_sample_paper_fills_every_readable_region():
    pdf = SAMPLE_PAPER.read_bytes()
    layout = _sample_paper_layout()

    read = read_text_layer(pdf, layout)

    assert [(page.index, page.ok) for page in read.pages] == [(0, True), (1, True)]
    first, second = read.layout_results
    by_label = {region["label"]: region for region in first}
    assert by_label["doc_title"]["content"].startswith("The Coefficient of Rodential Efficiency")
    assert by_label["paragraph_title"]["content"] == "Abstract"
    assert "Coefficient of Rodential Efficiency (CRE)" in by_label["abstract"]["content"]
    assert (
        by_label["figure_title"]["content"] == "Table 1. Simulated sample characteristics by group."
    )
    assert by_label["table"]["content"].startswith(
        "<table><thead><tr><th>Group</th><th>N</th><th>Mean CRE</th><th>SD</th></tr></thead>"
        "<tbody><tr><td>A</td><td>12</td><td>0.91</td><td>0.14</td></tr>"
    )
    assert by_label["table"]["_text_layer_table"] is True
    # A figure is not read, and not counted unread.
    assert by_label["image"]["content"] == ""
    assert "_text_layer_unread" not in by_label["image"]
    assert second[1]["content"].startswith("[1] Vole, A., & Capybarov, B. (2023).")
    for region in (*first, *second):
        if region["task_type"] != "skip":
            assert region["_native_text_used"] is True, region["label"]
    assert read.tables_rebuilt == 1
    assert read.unread == {}
    assert [w.code for w in read.warnings] == [WarningCode.TEXT_LAYER_TABLE_REBUILT]
    # The input layout is left as it was.
    assert layout[0][0]["content"] == ""


def test_native_text_fixture_is_read():
    pdf = (FIXTURES / "native_text_sample.pdf").read_bytes()

    read = read_text_layer(pdf, [[_region("text", [50, 50, 950, 950])]])

    assert read.pages[0].ok
    assert read.layout_results[0][0]["content"] == (
        "The quick brown fox jumps over the lazy dog.\r\nAnother line of text for robustness."
    )
    assert read.warnings == []


def test_page_furniture_formulas_and_short_regions():
    pdf = build_pdf(
        [
            PageSpec(
                text("Journal of Tests 12 (2020) 1-10", 72, 760)
                + _lines(_PROSE[:3])
                + text("x = a + b", 200, 600)
                + text("(1)", 500, 600)
                + text("2.1", 72, 560, size=12)
                + text("7", 300, 40)
            )
        ]
    )
    layout = [
        [
            _region("header", _box(60, 754, 300, 772)),
            _region("text", _paragraph_box(3)),
            _region("formula", _box(190, 594, 260, 612), task="formula"),
            _region("formula_number", _box(495, 594, 520, 612)),
            _region("paragraph_title", _box(60, 554, 100, 574)),
            _region("footer", _box(290, 34, 320, 52)),
        ]
    ]

    read = read_text_layer(pdf, layout)

    header, body, formula, number, heading, footer = read.layout_results[0]
    assert header["content"] == "Journal of Tests 12 (2020) 1-10"
    assert body["content"].startswith("We measured the reading speed")
    assert formula["content"] == "x = a + b"
    assert formula["_formula_source"] == "text_layer"
    assert [r["_text_layer_kind"] for r in read.layout_results[0]] == [
        "text",
        "text",
        "formula_plain",
        "text",
        "text",
        "unread",
    ]
    assert number["content"] == "(1)"
    assert heading["content"] == "2.1"
    # One digit is below the three-character allowance of a footer.
    assert footer["content"] == ""
    assert footer["_text_layer_unread"] is True
    assert read.formulas_read == 1
    assert read.unread == {"footer": 1}
    codes = [w.code for w in read.warnings]
    assert codes == [WarningCode.TEXT_LAYER_REGION_UNREAD, WarningCode.TEXT_LAYER_FORMULA_TEXT]
    assert "footer x1" in read.warnings[0].message


def test_native_filled_region_is_kept():
    pdf = (FIXTURES / "native_text_sample.pdf").read_bytes()
    region = _region("text", [50, 50, 950, 950])
    region.update(content="already read", _native_text_used=True)

    read = read_text_layer(pdf, [[region]])

    assert read.layout_results[0][0]["content"] == "already read"
    assert read.filled == {"text": 1}


@pytest.mark.parametrize("label", ["doc_title", "paragraph_title", "abstract", "vision_footnote"])
def test_private_use_code_points_are_dropped_from_a_region_the_native_pass_filled(label):
    """That pass sets only body text and references aside for them."""
    pdf = (FIXTURES / "native_text_sample.pdf").read_bytes()
    region = _region(label, [50, 50, 950, 950])
    region.update(content="Aims \ue0a1 and \ue123ndings", _native_text_used=True)

    read = read_text_layer(pdf, [[region]])

    assert read.layout_results[0][0]["content"] == "Aims  and ndings"
    assert (read.private_use_dropped, read.private_use_inside) == (2, 1)
    assert WarningCode.TEXT_LAYER_PRIVATE_USE_DROPPED in [w.code for w in read.warnings]
    # A second read counts them once.
    again = read_text_layer(pdf, read.layout_results)
    assert (again.private_use_dropped, again.private_use_inside) == (2, 1)


def test_a_filled_region_of_private_use_code_points_alone_is_empty():
    pdf = build_pdf([PageSpec(_lines(_PROSE[:3]))])
    icon = _region("paragraph_title", _box(60, 500, 100, 520))
    icon.update(content="\ue0a1 \ue0a2 \ue0a3", _native_text_used=True)

    read = read_text_layer(pdf, [[_region("text", _paragraph_box(3)), icon]])

    assert read.layout_results[0][1]["content"] == ""
    assert read.unread == {"paragraph_title": 1}


def test_each_page_is_read_before_the_next_is_loaded(monkeypatch):
    """All pages of a long scan at once would take gigabytes."""
    from bibr.ocr import text_layer

    steps = []
    for name in ("_load_page", "_read_page"):
        step = getattr(text_layer, name)

        def spy(*args, _name=name, _step=step, **kwargs):
            steps.append(_name)
            return _step(*args, **kwargs)

        monkeypatch.setattr(text_layer, name, spy)
    pdf = build_pdf([PageSpec(_lines(_PROSE[:3])), PageSpec(_lines(_PROSE[:3]))])

    read = read_text_layer(pdf, [[_region("text", _paragraph_box(3))] for _ in range(2)])

    assert read.filled == {"text": 2}
    assert steps == ["_load_page", "_read_page"] * 2


def test_page_indices_map_layout_to_absolute_pages():
    pdf = build_pdf([PageSpec(text("First page text", 72, 700)), PageSpec(_lines(_PROSE[:2]))])

    read = read_text_layer(pdf, [[_region("text", _paragraph_box(2))]], page_indices=[1])

    assert read.pages[0].index == 1
    assert read.layout_results[0][0]["content"].startswith("We measured the reading speed")


def test_caption_box_drops_figure_text_above_the_caption():
    # The figure text is set at 6 pt. A line's size is its median glyph height, and
    # digits stand taller than lowercase, so 7 pt axis numbers measure 0.915 of the
    # 10 pt caption with Linux's Helvetica and over the 0.92 cut with macOS's.
    pdf = build_pdf(
        [
            PageSpec(
                text("0", 100, 440, size=6)
                + text("10", 200, 440, size=6)
                + text("20", 300, 440, size=6)
                + text("Time (s)", 190, 428, size=6)
                + text("Figure 2. Response time by condition in the two", 72, 410)
                + text("experiments of the study.", 72, 397)
            )
        ]
    )
    caption = _region("figure_title", _box(60, 390, 400, 452))

    read = read_text_layer(pdf, [[caption]])

    assert read.layout_results[0][0]["content"] == (
        "Figure 2. Response time by condition in the two\r\nexperiments of the study."
    )
    # The region keeps the layout model's box.
    assert read.layout_results[0][0]["bbox_2d"] == caption["bbox_2d"]


def test_caption_printed_up_the_page_keeps_its_title():
    """On the page the title stands above its label, where text of a figure is cut off."""
    up = "BT /F1 %d Tf 0 1 -1 0 110 %d Tm (%s) Tj ET\n"
    label = (up % (10, 60, "TABLE 3")).encode()
    title = (up % (8, 120, "| Thickness of the ice by lake")).encode()
    pdf = build_pdf([PageSpec(label + text("The ice was thick.", 300, 700) + title)])

    read = read_text_layer(pdf, [[_region("figure_title", _box(98, 55, 114, 300))]])

    assert read.layout_results[0][0]["content"].split() == [
        *("TABLE", "3", "|", "Thickness", "of", "the", "ice", "by", "lake")
    ]


def test_a_hyphen_at_the_end_of_a_caption_region_stays_for_its_next_column():
    from bibr.ocr.native_text import _resolve_region_hyphens

    text = "Fig. 1 Partici\x02pants and over\x02"

    assert _resolve_region_hyphens(text, "figure_title") == "Fig. 1 Participants and over-"


def test_caption_box_keeps_the_text_beside_the_label():
    """Pdfium can end the line after a label. The words beside it reach higher than its
    capitals, and most of their letters are lower."""
    from types import SimpleNamespace

    from bibr.ocr.text_layer import _snapped_caption_box

    label = ("FIGURE 6", (77.0, 906.0, 141.0, 913.0), 7.0)
    beside = ("| Legend on next page.", (155.0, 905.0, 290.0, 915.0), 5.0)
    axis = ("Time (s)", (100.0, 890.0, 150.0, 897.0), 5.0)
    page = SimpleNamespace(lines=[label, beside, axis])

    assert _snapped_caption_box(page, [72, 902, 297, 916]) is None
    assert _snapped_caption_box(page, [72, 888, 297, 916]) == [76.0, 904.0, 291.0, 916.0]


def test_caption_without_a_caption_start_reads_the_whole_box():
    pdf = build_pdf(
        [PageSpec(text("Mean scores", 72, 440, size=7) + text("Notes on the data.", 72, 420))]
    )

    read = read_text_layer(pdf, [[_region("figure_title", _box(60, 414, 400, 452))]])

    assert read.layout_results[0][0]["content"] == "Mean scores\r\nNotes on the data."


@pytest.mark.parametrize("top", [437, 443], ids=["below the label", "through the label"])
def test_caption_box_takes_in_the_label_line_it_cuts_off(top):
    pdf = build_pdf(
        [
            PageSpec(
                text("0.5", 200, 455)
                + text("Figure 4", 72, 440)
                + text("Reading speed in the two groups.", 72, 426)
            )
        ]
    )
    figure = _region("image", _box(60, 438, 400, 600), "skip")
    caption = _region("figure_title", _box(60, 420, 400, top))

    read = read_text_layer(pdf, [[figure, caption]])

    assert read.layout_results[0][1]["content"] == "Figure 4\r\nReading speed in the two groups."
    assert read.layout_results[0][1]["bbox_2d"] == caption["bbox_2d"]


@pytest.mark.parametrize(
    ("above", "y", "caption"),
    [
        pytest.param("Reading speed", 440, "in the two groups.", id="no label"),
        pytest.param("Figure 4", 460, "Reading speed in the two groups.", id="further away"),
        pytest.param("Figure 4", 440, "Table 2. Reading speed.", id="caption has a label"),
    ],
)
def test_caption_box_leaves_other_lines_above_it_out(above, y, caption):
    pdf = build_pdf([PageSpec(text(above, 72, y) + text(caption, 72, 426))])

    read = read_text_layer(pdf, [[_region("figure_title", _box(60, 420, 400, 437))]])

    assert read.layout_results[0][0]["content"] == caption


def test_caption_box_leaves_out_a_label_that_another_region_reads():
    pdf = build_pdf([PageSpec(text("Figure 4", 72, 440) + text("Reading speed.", 72, 426))])
    regions = [
        _region("paragraph_title", _box(60, 438, 400, 450)),
        _region("figure_title", _box(60, 420, 400, 437)),
    ]

    read = read_text_layer(pdf, [regions])

    assert [r["content"] for r in read.layout_results[0]] == ["Figure 4", "Reading speed."]


def test_caption_box_starts_under_a_label_it_cuts_when_another_region_reads_that():
    pdf = build_pdf(
        [PageSpec(text("Table 1", 72, 440) + text("Risk factors for a fall.", 72, 426))]
    )
    regions = [
        _region("figure_title", _box(60, 438, 200, 450)),
        # The upper edge runs through the label: only its low letters lie inside.
        _region("figure_title", _box(60, 420, 400, 443.5)),
    ]

    read = read_text_layer(pdf, [regions])

    assert [r["content"] for r in read.layout_results[0]] == ["Table 1", "Risk factors for a fall."]


def test_a_label_line_that_a_caption_box_takes_in_is_not_boxed_again():
    pdf = build_pdf([PageSpec(text("Figure 4", 72, 440) + text("Reading speed.", 72, 426))])
    regions = [
        _region("image", _box(60, 460, 400, 600), "skip"),
        _region("figure_title", _box(60, 420, 400, 437)),
    ]

    read = read_text_layer(pdf, [regions])

    assert [r["content"] for r in read.layout_results[0]] == ["", "Figure 4\r\nReading speed."]


@pytest.mark.parametrize("reader", [None, "aside_text", "text"])
def test_a_caption_that_layout_left_out_is_boxed(reader):
    rows = b"".join(
        text(cell, 80 + 100 * col, 600 - 15 * row)
        for row, cells in enumerate(_TABLE_ROWS)
        for col, cell in enumerate(cells)
    )
    margin = [
        (name, 430, 600 - 12 * k)
        for k, name in enumerate(["Table S1", "Scores by age", "and name."])
    ]
    pdf = build_pdf(
        [PageSpec(rows + b"".join(text(*line) for line in margin) + _lines(_PROSE[:3], top=500.0))]
    )
    regions = [
        _region("table", _box(70, 560, 340, 615), task="table"),
        _region("text", _paragraph_box(3, top=500.0)),
        *([_region(reader, _box(420, 570, 560, 612), None)] if reader else []),
    ]

    read = read_text_layer(pdf, [regions])

    labels = [region["label"] for region in read.layout_results[0]]
    if reader == "text":
        assert labels == ["table", "text", "text"]
    else:
        assert labels == ["table", "figure_title", "text", *([reader] if reader else [])]
        assert read.layout_results[0][1]["content"] == "Table S1\r\nScores by age\r\nand name."


@pytest.mark.parametrize(
    ("second", "gap", "parts"),
    [("Table 2 Times", 40, 2), ("Table 1 Notes", 40, 1), ("Table 2 Times", 15, 1)],
    ids=["two tables", "one label", "no blank band"],
)
def test_a_box_around_two_tables_is_parted_at_the_second_caption(second, gap, parts):
    """The captions stand in the margin, each beside the top of its table."""
    tops = [600, 600 - 15 * (len(_TABLE_ROWS) - 1) - gap]
    rows = b"".join(
        text(cell, 80 + 100 * col, top - 15 * row)
        for top in tops
        for row, cells in enumerate(_TABLE_ROWS)
        for col, cell in enumerate(cells)
    )
    captions = b"".join(
        text(name, 430, top) for name, top in zip(["Table 1 Scores", second], tops, strict=True)
    )
    pdf = build_pdf([PageSpec(rows + captions + _lines(_PROSE[:3], top=440.0))])
    regions = [
        _region("table", _box(70, 500, 340, 615), task="table"),
        *(_region("figure_title", _box(420, top - 5, 560, top + 12)) for top in tops),
        _region("text", _paragraph_box(3, top=440.0)),
    ]

    read = read_text_layer(pdf, [regions])

    tables = [r["content"] for r in read.layout_results[0] if r["label"] == "table"]
    assert len(tables) == parts
    if parts == 2:
        assert [_cells(html)[1] for html in tables] == [["Ann", "31", "0.82"]] * 2


def test_captions_of_the_tables_in_the_next_column_do_not_part_a_table():
    """Table 1 fills the left column; the caption of Table 3 stands level with its blank band."""
    ends = [("Name", "Age"), ("Ann", "31"), ("Bob", "27")]
    tall = [*((cells, 700 - 14 * k) for k, cells in enumerate(ends * 2))]
    tall += [(cells, 590 - 14 * k) for k, cells in enumerate(ends * 2)]
    small = [(cells, top - 14 * k) for top in (686, 576) for k, cells in enumerate(ends)]
    page = b"".join(
        text(cell, left + 80 * col, y)
        for left, rows in ((45, tall), (330, small))
        for cells, y in rows
        for col, cell in enumerate(cells)
    )
    page += b"".join(text(f"Table {n} Ages", 330, y) for n, y in ((2, 700), (3, 590)))
    regions = [
        _region("table", _box(40, 515, 240, 712), task="table"),
        *(
            region
            for top in (700, 590)
            for region in (
                _region("figure_title", _box(325, top - 4, 460, top + 11)),
                _region("table", _box(325, top - 46, 520, top - 4), task="table"),
            )
        ),
    ]

    read = read_text_layer(build_pdf([PageSpec(page)]), [regions])

    assert [region["label"] for region in read.layout_results[0]] == [r["label"] for r in regions]


@pytest.mark.parametrize(
    ("last", "label", "boxed"),
    [
        ("The first group had the highest scores, as is shown in", "text", False),
        ("The first group had the highest scores of all.", "text", True),
        ("Scores of the two groups", "paragraph_title", True),
    ],
    ids=["an open sentence", "a whole sentence", "a heading"],
)
def test_a_missed_caption_does_not_go_on_the_sentence_over_it(last, label, boxed):
    page = _lines([last, "Table 2. The scores of the others were lower."])
    page += _lines(["Ann 31 0.82", "Bob 27 0.75"], top=600.0)
    regions = [
        _region(label, _paragraph_box(1)),
        _region("table", _box(60, 580, 400, 614), task="table"),
    ]

    read = read_text_layer(build_pdf([PageSpec(page)]), [regions])

    captions = ["figure_title"] if boxed else []
    assert [region["label"] for region in read.layout_results[0]] == [label, *captions, "table"]


def test_a_sentence_in_no_region_is_not_boxed_as_a_caption():
    pdf = build_pdf([PageSpec(text("Table 1 shows the scores of the groups.", 72, 640))])
    image = _region("image", _box(60, 300, 400, 600), "skip")

    read = read_text_layer(pdf, [[image]])

    assert [region["label"] for region in read.layout_results[0]] == ["image"]


def test_the_mixed_lines_of_a_sideways_page_are_no_caption():
    """Characters printed upwards, close together, make one "line" of a caption and its table."""
    up = (0.0, 1.0, -1.0, 0.0)
    columns = ["Table 9 By age", "Name Age Year", *(" ".join(row) for row in _TABLE_ROWS)]
    pdf = build_pdf(
        [PageSpec(b"".join(text(c, 100 + 8 * k, 300, matrix=up) for k, c in enumerate(columns)))]
    )
    regions = [
        _region("figure_title", _box(92, 290, 101, 400)),
        _region("table", _box(118, 290, 140, 400), task="table"),
    ]

    read = read_text_layer(pdf, [regions])

    assert [region["label"] for region in read.layout_results[0]] == ["figure_title", "table"]


# --- Boxes that are no tables ------------------------------------------------

_ABBREVIATIONS = [("AIC", "Akaike information"), ("", "criterion"), ("CT", "Computed tomography")]


def _abbreviations(heading: str, *, over: Sequence[str] = (), beside: str = "") -> bytes:
    """A list under its heading; *over* are the lines above the heading.

    *beside* stands in the heading's row but is drawn last, as in a table drawn
    column by column.
    """
    return (
        b"".join(text(line, 72, 600 + 24 * k) for k, line in enumerate(reversed(over), 1))
        + text(heading, 72, 600)
        + b"".join(
            text(short, 72, 586 - 12 * k) + text(name, 160, 586 - 12 * k)
            for k, (short, name) in enumerate(_ABBREVIATIONS)
        )
        + text(beside, 260, 600)
    )


@pytest.mark.parametrize(
    "top", [598, 604, 612], ids=["under the heading", "cuts it", "takes it in"]
)
@pytest.mark.parametrize("label", ["paragraph_title", "text", None])
def test_a_list_of_abbreviations_is_text_under_its_heading(top, label):
    pdf = build_pdf([PageSpec(_abbreviations("Abbreviations"))])
    title = [_region(label, _box(60, 597, 200, 611))] if label else []
    table = _region("table", _box(60, 556, 400, top), task="table")

    read = read_text_layer(pdf, [[*title, table]])

    # Each entry is a paragraph, and a line under the meanings goes on the entry over it.
    assert [(r["label"], r["content"]) for r in read.layout_results[0]] == [
        ("paragraph_title", "Abbreviations"),
        ("text", "AIC Akaike information\r\ncriterion"),
        ("text", "CT Computed tomography"),
    ]
    assert [r.get("_list_entry") for r in read.layout_results[0]] == [None, True, True]


@pytest.mark.parametrize(
    ("heading", "over", "beside"),
    [
        ("Outcomes", [], ""),
        ("List of abbreviations", ["Table 1"], ""),
        ("Abbreviations", ["Table 4. The quantities that were", "measured in both groups."], ""),
        ("Abbreviations", [], "Unit"),
    ],
    ids=["another heading", "title of a table", "column under a caption", "first of the columns"],
)
def test_a_table_under_other_words_stays_a_table(heading, over, beside):
    pdf = build_pdf([PageSpec(_abbreviations(heading, over=over, beside=beside))])
    table = _region("table", _box(60, 556, 400, 612), task="table")

    read = read_text_layer(pdf, [[table]])

    assert read.layout_results[0][-1]["label"] == "table"


def test_a_list_of_additional_files_is_text():
    files = [f"Supplementary Material {k}." for k in range(1, 4)]
    table = _region("table", _box(60, 660, 400, 714), task="table")

    read = read_text_layer(build_pdf([PageSpec(_lines(files))]), [[table]])

    assert [(r["label"], r["content"]) for r in read.layout_results[0]] == [
        ("text", name) for name in files
    ]


def test_a_table_about_additional_files_stays_a_table():
    rows = [("Supplementary Material 1", "Survey"), ("Supplementary Material 2", "Code")]
    page = b"".join(
        text(name, 72, 700 - 14 * k) + text(what, 300, 700 - 14 * k)
        for k, (name, what) in enumerate(rows)
    )
    table = _region("table", _box(60, 674, 400, 714), task="table")

    read = read_text_layer(build_pdf([PageSpec(page)]), [[table]])

    assert read.layout_results[0][0]["label"] == "table"


@pytest.mark.parametrize(("page", "label"), [(0, "text"), (1, "table")], ids=["first", "second"])
def test_the_address_box_of_the_first_page_is_text(page, label):
    box = text("Address for correspondence: A. Vole, Rodent Institute.", 72, 600) + text(
        "Submitted: 14 Apr. 2026", 400, 600
    )
    pdf = build_pdf(
        [PageSpec(_lines(_PROSE[:3])), PageSpec(_lines(_PROSE[:3]))][:page] + [PageSpec(box)]
    )
    table = _region("table", _box(60, 590, 560, 614), task="table")

    read = read_text_layer(pdf, [*[[]] * page, [table]])

    assert read.layout_results[page][0]["label"] == label


# --- Tables ------------------------------------------------------------------

_TABLE_ROWS = [("Name", "Age", "Score"), ("Ann", "31", "0.82"), ("Bob", "27", "0.75")]


def _table_pdf() -> bytes:
    content = b"".join(
        text(cell, 100 + 100 * col, 600 - 15 * row)
        for row, cells in enumerate(_TABLE_ROWS)
        for col, cell in enumerate(cells)
    )
    return build_pdf([PageSpec(content)])


def test_three_by_three_table_becomes_html_the_table_parser_reads():
    from bibr.structure.parse_media import MediaHandlersMixin

    pdf = _table_pdf()

    read = read_text_layer(pdf, [[_region("table", _box(90, 560, 360, 615), task="table")]])

    html = read.layout_results[0][0]["content"]
    assert read.layout_results[0][0]["_text_layer_kind"] == "table_rebuilt"
    assert read.layout_results[0][0]["_text_layer_table_doubtful"] is True
    assert html == (
        "<table><thead>"
        "<tr><th>Name</th><th>Age</th><th>Score</th></tr>"
        "</thead><tbody>"
        "<tr><td>Ann</td><td>31</td><td>0.82</td></tr>"
        "<tr><td>Bob</td><td>27</td><td>0.75</td></tr>"
        "</tbody></table>"
    )
    frame, _ = MediaHandlersMixin._parse_html_table_with_header_depth(html)
    assert list(frame.columns) == ["Name", "Age", "Score"]
    assert frame.values.tolist() == [["Ann", "31", "0.82"], ["Bob", "27", "0.75"]]
    assert [w.code for w in read.warnings] == [WarningCode.TEXT_LAYER_TABLE_REBUILT]


def test_a_list_of_abbreviations_has_no_values_to_check():
    names = [("CI", "Confidence interval"), ("OR", "Odds ratio"), ("SD", "Standard deviation")]
    content = b"".join(
        text(cell, 100 + 100 * col, 600 - 15 * row)
        for row, cells in enumerate(names)
        for col, cell in enumerate(cells)
    )
    table = _region("table", _box(90, 560, 360, 615), task="table")

    [[table]] = read_text_layer(build_pdf([PageSpec(content)]), [[table]]).layout_results

    assert table["_text_layer_table_rows"] == [list(row) for row in names]
    assert table["_text_layer_table_doubtful"] is False


@pytest.mark.parametrize(
    ("line", "first_name"),
    [("Table 1 Scores by age", "Name"), ("Scores by age", "Scores by age Name")],
)
def test_a_caption_inside_the_box_of_its_table_is_no_row(line, first_name):
    # The layout model's box of a table can hold the caption printed close above it. A heading
    # inside a table gets the caption's label, too, and has to stay.
    rows = b"".join(
        text(cell, 100 + 100 * col, 600 - 15 * row)
        for row, cells in enumerate(_TABLE_ROWS)
        for col, cell in enumerate(cells)
    )
    pdf = build_pdf([PageSpec(text(line, 100, 615) + rows)])
    caption = _region("figure_title", _box(90, 611, 360, 626))
    table = _region("table", _box(90, 560, 360, 626), task="table")

    read = read_text_layer(pdf, [[caption, table]])

    caption, table = read.layout_results[0]
    assert caption["content"] == line
    (_, *names), *rest = map(list, _TABLE_ROWS)
    assert _cells(table["content"]) == [[first_name, *names], *rest]


def test_a_table_of_ticks_is_read():
    from bibr.ocr.text_layer import _fill_region, _PageText

    rows = [("Time", "Blood", "Pulse"), *((f"T{k}", "\u2713", "\u2713") for k in range(1, 9))]
    glyphs = [
        glyph
        for row, cells in enumerate(rows)
        for col, cell in enumerate(cells)
        for glyph in _glyphs(cell, 100 + 200 * col, 100 + 20 * row)
    ]
    chars = [(ch, tuple(box)) for ch, *box in glyphs]
    page = _PageText(0, (0.0, 0.0, 612.0, 792.0), 0, len(chars), False, [], chars, [])
    table = _region("table", [90, 90, 600, 290], task="table")

    assert _fill_region(page, table, min_printable_ratio=0.85) == "filled"
    assert _cells(table["content"])[1:] == [[f"T{k}", "\u2713", "\u2713"] for k in range(1, 9)]


def _glyphs(word: str, x: float, y: float, *, width: float = 6.0, height: float = 10.0):
    return [
        (ch, x + width * k, y, x + width * (k + 1) - 2.0, y + height) for k, ch in enumerate(word)
    ]


def test_table_builder_lets_a_spanning_header_cross_a_column_gap():
    chars = _glyphs("Reaction time condition", 100, 10)
    for row in range(1, 8):
        y = 10 + 16 * row
        chars += _glyphs(f"r{row}", 100, y) + [(" ", 0, 0, 0, 0)]
        chars += _glyphs(f"{row}0", 200, y) + [(" ", 0, 0, 0, 0)]
        chars += _glyphs(f"{row}.5", 300, y)

    html = build_table_html(chars)

    assert html is not None
    # The header crosses the first gap: it spans columns, so it goes whole
    # into the column it starts in, and the columns stay those of the data.
    assert html.startswith(
        "<table><thead><tr><th>Reaction time condition</th><th></th><th></th></tr></thead>"
    )
    assert "<tr><td>r1</td><td>10</td><td>1.5</td></tr>" in html
    assert html.count("<tr>") == 8


_SMALL_TABLE = [
    [("Group", 100), ("N", 200), ("Mean", 300), ("SD", 400)],
    *[[(f"G{k}", 100), ("12", 200), (f"0.9{k}", 300), ("0.14", 400)] for k in range(4)],
]


def _table_glyphs(rows: list[list[tuple[str, float]]], *, top: float = 10.0) -> list:
    chars: list = []
    for k, cells in enumerate(rows):
        for cell, x in cells:
            chars += _glyphs(cell, x, top + 16 * k) + [(" ", 0, 0, 0, 0)]
    return chars


def _cells(html: str) -> list[list[str]]:
    import re

    return [
        re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", row) for row in re.findall(r"<tr>(.*?)</tr>", html)
    ]


@pytest.mark.parametrize(
    ("where", "row", "one_cell"),
    [
        # A note under a five-row table, one phrase across every column.
        ("below", [("Note. Values are means across the four groups of the study.", 100)], True),
        # A title line over it.
        ("above", [("Table 2 Descriptive statistics of the four groups", 100)], True),
        # A group header, one phrase over the Mean and SD columns.
        ("above", [("Reaction time in ms", 290)], True),
        # A group header row of two phrases, the second crossing Mean | SD.
        ("above", [("Sample", 100), ("Reaction time in ms", 290)], False),
    ],
    ids=["note", "title", "group-header", "two-phrase-header"],
)
def test_a_small_table_keeps_its_columns_under_a_row_that_spans_them(where, row, one_cell):
    from bibr.structure.parse_media import MediaHandlersMixin

    rows = [*_SMALL_TABLE, row] if where == "below" else [row, *_SMALL_TABLE]

    html = build_table_html(_table_glyphs(rows))

    assert html is not None
    cells = _cells(html)
    assert all(len(cells_of_row) == 4 for cells_of_row in cells)
    data = cells[:-1] if where == "below" else cells[1:]
    assert data[0] == ["Group", "N", "Mean", "SD"]
    assert data[1:] == [[f"G{k}", "12", f"0.9{k}", "0.14"] for k in range(4)]
    if one_cell:
        # The spanning row is one cell, in the column it starts in.
        spanning = cells[-1] if where == "below" else cells[0]
        assert [cell for cell in spanning if cell] == [row[0][0]]
        assert spanning.index(row[0][0]) == (2 if row[0][1] > 250 else 0)
    frame, _ = MediaHandlersMixin._parse_html_table_with_header_depth(html)
    assert frame.shape[1] == 4


def test_a_tight_data_row_is_split_word_by_word():
    # The label runs close to the next cell, so the separator the other rows
    # show falls inside its phrase; a row of several phrases is still split
    # word by word.
    rows = [*_SMALL_TABLE, [("Total sample", 100), ("1234567", 176), ("0.9", 300), ("0.1", 400)]]

    html = build_table_html(_table_glyphs(rows))

    assert html is not None
    assert _cells(html)[-1] == ["Total sample", "1234567", "0.9", "0.1"]


def test_table_builder_joins_tight_digit_boxes_and_escapes_cells():
    # Narrow digits leave a gap of a third of a height between their boxes.
    chars = [("1", 0, 0, 4, 10), ("2", 7, 0, 11, 10), (" ", 0, 0, 0, 0), ("<", 40, 0, 46, 10)]
    chars += [(".", 46, 0, 48, 10), ("0", 48, 0, 54, 10), ("5", 54, 0, 60, 10)]

    assert build_table_html(chars) == "<table><tr><td>12</td><td>&lt;.05</td></tr></table>"
    assert build_table_html([(" ", 0, 0, 0, 0)]) is None


def _placed(lines: list[list[tuple[str, float]]], tops: list[float]) -> list:
    """Glyphs for printed lines of (text, x) cells, each line at its own top."""
    chars: list = []
    for cells, top in zip(lines, tops, strict=True):
        for cell, x in cells:
            chars += _glyphs(cell, x, top) + [(" ", 0, 0, 0, 0)]
    return chars


def test_a_wrapped_text_cell_stays_in_its_row():
    # The description wraps onto a second line set closer than the rows are,
    # and a word broken at the line end is joined again.
    lines = [
        [("Theme", 100), ("Description", 300)],
        [("Access", 100), ("Long wait for infor-", 300)],
        [("mation", 300)],
        [("Cost", 100), ("Fees", 300)],
    ]

    html = build_table_html(_placed(lines, [10, 40, 54, 80]))

    assert html is not None
    assert _cells(html) == [
        ["Theme", "Description"],
        ["Access", "Long wait for information"],
        ["Cost", "Fees"],
    ]


def test_a_table_set_solid_keeps_each_heading_line_a_row():
    # Every line sits as close as wrapped text would, but the data rows show
    # that is the table's row pitch: a heading in the stub is not glued to the
    # data row next to it.
    lines = [
        [("Gender, n (%)", 100)],
        [("Male", 110), ("100 (50.5)", 250), ("6 (24.0)", 350)],
        [("Female", 110), ("98 (49.5)", 250), ("19 (76.0)", 350)],
        [("Age (years)", 100)],
        [("Mean (SD)", 110), ("74.4 (5.94)", 250), ("75.6 (4.93)", 350)],
    ]

    html = build_table_html(_placed(lines, [10 + 13 * k for k in range(5)]))

    assert html is not None
    assert [row[0] for row in _cells(html)] == [
        "Gender, n (%)",
        "Male",
        "Female",
        "Age (years)",
        "Mean (SD)",
    ]


def test_a_glossary_set_solid_keeps_each_line_a_row():
    # A table of text: every line fills every column, so each one is a row.
    lines = [
        [("Term", 100), ("Meaning", 160), ("Term", 400), ("Meaning", 460)],
        [("BAM", 100), ("Beacon Alert Message", 160), ("CS", 400), ("Content Store", 460)],
        [("CSR", 100), ("Camper Server", 160), ("DM", 400), ("Data Message", 460)],
        [("FS", 100), ("Fire Sensor", 160), ("HC", 400), ("Hop Count", 460)],
    ]

    html = build_table_html(_placed(lines, [10 + 13 * k for k in range(4)]))

    assert html is not None
    assert _cells(html)[1:] == [
        ["BAM", "Beacon Alert Message", "CS", "Content Store"],
        ["CSR", "Camper Server", "DM", "Data Message"],
        ["FS", "Fire Sensor", "HC", "Hop Count"],
    ]


def test_a_table_printed_turned_a_quarter_is_read_upright():
    upright = _table_glyphs(_SMALL_TABLE)
    # Turned anticlockwise: the text runs up the page.
    turned = [(ch, y0, 1000.0 - x1, y1, 1000.0 - x0) for ch, x0, y0, x1, y1 in upright]

    assert build_table_html(turned) == build_table_html(upright)
    assert _cells(build_table_html(turned) or "")[1] == ["G0", "12", "0.90", "0.14"]


def test_page_aspect_follows_the_rendered_page():
    from types import SimpleNamespace

    from bibr.ocr.text_layer import _page_aspect

    assert _page_aspect(SimpleNamespace(crop_box=(0, 0, 595, 842), rotation=0)) == 842 / 595
    assert _page_aspect(SimpleNamespace(crop_box=(0, 0, 595, 842), rotation=90)) == 595 / 842
    assert _page_aspect(SimpleNamespace(crop_box=(0, 0, 0, 842), rotation=0)) is None
    # The gap constants were set on A4, which reads as with no aspect at all.
    chars = _table_glyphs(_SMALL_TABLE)
    assert build_table_html(chars, aspect=2**0.5) == build_table_html(chars)


def test_table_region_marks_unmapped_glyphs_and_drops_private_use():
    from bibr.ocr.text_layer import _fill_region, _PageText

    glyphs = _table_glyphs(_SMALL_TABLE)
    # A math font's unmapped bracket, an icon from the private-use area, and a
    # separator control, which only ends a word.
    glyphs += _glyphs("\x05x", 100, 90) + [("", 120, 90, 124, 100)] + _glyphs("y\x1fz", 200, 90)
    page = _PageText(
        0, (0, 0, 595, 842), 0, len(glyphs), False, [], [(ch, box) for ch, *box in glyphs], []
    )
    region = _region("table", [0, 0, 1000, 1000], task="table")

    assert _fill_region(page, region, min_printable_ratio=0.85) == "filled"

    last = _cells(region["content"])[-1]
    assert last[0] == "�x"
    assert "y z" in " ".join(last)
    assert "\x05" not in region["content"] and "" not in region["content"]
    assert region["_unmapped_glyphs"] == 1
    assert region["_private_use_dropped"] == 1


@pytest.mark.parametrize(
    ("rows", "outcome"),
    [
        (
            [("\x01\x01\x10\x10", "\x01WDVN\x11KWPO"), ("\x01\x01\x10\x10", "\x01VWLPXOL\x11MV")],
            "rejected",
        ),
        ([("Mean", "\x05SD\x06", "\x05SE\x06"), ("1.2", "\x05.12\x06", "\x05.34\x06")], "filled"),
        ([("Smith 2001", "\x05" * 4), ("Jones 2019", "\x05\x05\x06\x06")], "filled"),
        ([("Di\x03erence", "1.2"), ("Speed", "0.4")], "filled"),
    ],
    ids=["file names", "brackets", "stars", "a ligature"],
)
def test_a_table_in_a_font_without_a_character_map_is_left_unread(rows, outcome):
    """The letters of such a font are wrong too: the first case prints "task.html", "stimuli.js"."""
    from bibr.ocr.text_layer import _fill_region, _PageText

    glyphs = [
        glyph
        for k, cells in enumerate(rows * 3)
        for col, cell in enumerate(cells)
        for glyph in _glyphs(cell, 100 + 200 * col, 30 + 13 * k)
    ]
    page = _PageText(
        0, (0, 0, 595, 842), 0, len(glyphs), False, [], [(ch, box) for ch, *box in glyphs], []
    )
    region = _region("table", [0, 0, 1000, 1000], task="table")

    assert _fill_region(page, region, min_printable_ratio=0.85) == outcome


def test_table_region_reads_a_letter_composed_with_its_accent():
    # "x" under a circumflex has no single code point, so the page reader hands
    # the pair over as one glyph of two characters (an estimate in a statistics
    # table). Reading it as one character raised, and the paper lost its text layer.
    from bibr.ocr.text_layer import _fill_region, _PageText

    glyphs = _table_glyphs(_SMALL_TABLE)
    glyphs += [("x\u0302", 100, 90, 104, 100)] + _glyphs("=1", 106, 90)
    # A private-use glyph of two code points, right before a composed letter.
    glyphs += [("\ue000\ue001", 200, 90, 204, 100), ("d\u0304", 206, 90, 210, 100)]
    page = _PageText(
        0, (0, 0, 595, 842), 0, len(glyphs), False, [], [(ch, box) for ch, *box in glyphs], []
    )
    region = _region("table", [0, 0, 1000, 1000], task="table")

    assert _fill_region(page, region, min_printable_ratio=0.85) == "filled"

    last = " ".join(_cells(region["content"])[-1])
    assert "x\u0302=1" in last and "d\u0304" in last
    assert "\ue000" not in region["content"]
    assert region["_private_use_dropped"] == 1
    assert region["_private_use_inside"] == 1
    assert "_unmapped_glyphs" not in region


def test_a_region_that_fails_inside_bibr_costs_only_itself(monkeypatch):
    import bibr.ocr.text_layer as text_layer

    def fail(*args, **kwargs):
        raise TypeError("a fault in the table reader")

    monkeypatch.setattr(text_layer, "_clean_table_chars", fail)
    pdf = _prose_pdf(_PROSE)
    layout = [
        [
            _region("text", _paragraph_box(6)),
            _region("table", _box(60, 100, 560, 300), task="table"),
        ]
    ]

    read = read_text_layer(pdf, layout)

    prose, table = read.layout_results[0]
    assert read.pages[0].ok
    assert prose["content"] and prose["_native_text_used"]
    assert table["content"] == "" and table["_text_layer_unread"]
    assert read.unread == {"table": 1}
    assert [w.code for w in read.warnings] == [WarningCode.TEXT_LAYER_READ_ERROR]
    assert "table x1" in read.warnings[0].message


# --- Page gates ----------------------------------------------------------------


def _prose_pdf(lines: list[str], extra: bytes = b"") -> bytes:
    return build_pdf([PageSpec(_lines(lines) + extra)])


def test_good_prose_page_passes_every_gate():
    pdf = _prose_pdf(_PROSE)

    read = read_text_layer(pdf, [[_region("text", _paragraph_box(6))]])

    page = read.pages[0]
    assert page.ok, page.metrics
    assert page.metrics["coverage"] == 1.0
    assert page.metrics["stopword_share"] > 0.2


@pytest.mark.parametrize("edge", [704.0, 702.5, 701.0, 699.0, 694.0, 691.5, 689.5, 688.5, 687.0])
def test_the_edge_between_two_text_boxes_breaks_no_line(edge):
    """The commas of a line stand lower than its letters, and its capitals higher."""
    lines = ["* Adjusted for age, sex, weight, and height.", *_PROSE]
    boxes = [_box(60, edge, 560, 714), _box(60, 610, 560, edge)]

    read = read_text_layer(_prose_pdf(lines), [[_region("text", box) for box in boxes]])

    contents = [region["content"].strip() for region in read.layout_results[0]]
    assert "\r\n".join(filter(None, contents)).split("\r\n") == lines


def test_caesar_shifted_text_layer_fails():
    pdf = _prose_pdf([_caesar(line) for line in _PROSE])

    read = read_text_layer(pdf, [[_region("text", _paragraph_box(6))]])

    page = read.pages[0]
    assert (page.ok, page.reason) == (False, "implausible_text")
    assert page.metrics["stopword_share"] < 0.04
    assert read.layout_results[0][0]["_text_layer_kind"] == "unread"


def test_an_unread_page_keeps_nothing_of_its_table():
    rows = b"".join(
        text(cell, 100 + 100 * col, 300 - 15 * row)
        for row, cells in enumerate(_TABLE_ROWS)
        for col, cell in enumerate(cells)
    )
    pdf = _prose_pdf([_caesar(line) for line in _PROSE], rows)
    table = _region("table", _box(90, 260, 360, 315), task="table")

    [[_, table]] = read_text_layer(
        pdf, [[_region("text", _paragraph_box(6)), table]]
    ).layout_results

    assert (table["_text_layer_kind"], table["content"]) == ("unread", "")
    assert not [key for key in table if key.startswith("_text_layer_table")]


def test_text_layer_without_word_spaces_fails():
    pdf = _prose_pdf([line.replace(" ", "") for line in _PROSE])

    read = read_text_layer(pdf, [[_region("text", _paragraph_box(6))]])

    assert read.pages[0].reason == "implausible_text"


def _minus_29(line: str) -> str:
    """A font whose codes sit 29 below Unicode: "The" reads as "7KH"."""
    return "".join(chr(ord(ch) - 29) if 61 < ord(ch) < 127 else ch for ch in line)


def test_text_layer_29_code_points_down_fails():
    pdf = _prose_pdf([_minus_29(line) for line in _PROSE])

    read = read_text_layer(pdf, [[_region("text", _paragraph_box(6))]])

    page = read.pages[0]
    assert (page.ok, page.reason) == (False, "implausible_text")
    assert page.metrics["common_letter_share"] < 0.3


_NAMES = (
    "Charles R. Ebersole, Olivia E. Atherton, Aimee L. Belanger, Hayley M. Skulborstad, "
    "Jill M. Allen, Jonathan B. Banks, Erica Baranski, Michael J. Bernstein, Diane B. V. "
    "Bonfiglio, Leanne Boucher, Elizabeth R. Brown, Nancy I. Budiman, Athena H. Cairo, "
    "Colin A. Capaldi, Christopher R. Chartier, Joanne M. Chung, David C. Cicero, Jennifer "
    "A. Coleman, John G. Conway, William E. Davis, Thierry Devos, Melody M. Fletcher, "
    "Komi German, Jon E. Grahe, Anthony D. Hermann, Joshua A. Hicks, Nathan Honeycutt"
)
_WORD_LIST = (
    "apple chair river candle window garden pencil bottle mirror basket ladder blanket "
    "hammer pillow kettle saddle wallet button carpet helmet lemon rocket violin tunnel "
    "planet castle silver orange anchor feather magnet bucket jacket lantern statue "
    "cabinet harbor trumpet compass meadow"
)


@pytest.mark.parametrize("text_", [_NAMES, _WORD_LIST], ids=["author-names", "word-list"])
def test_text_without_function_words_still_passes(text_):
    lexical = lexical_profile([text_])

    assert lexical["stopword_share"] < 0.04
    assert judge_page(coverage=1.0, rejected_regions=0, read_regions=1, lexical=lexical).ok


def test_a_region_the_text_layer_has_nothing_for_leaves_the_page_read():
    # A large block of printed matter drawn as paths (a screenshot of a form)
    # under six lines of prose: its region is unread, the prose is read.
    pdf = _prose_pdf(_PROSE, b"q 0 g 72 80 450 500 re f Q\n")
    layout = [[_region("text", _paragraph_box(6)), _region("text", _box(60, 70, 560, 590))]]

    read = read_text_layer(pdf, layout)

    page = read.pages[0]
    assert page.ok, page.metrics
    assert page.metrics["coverage"] < 0.5 and page.metrics["region_coverage"] == 0.5
    prose, block = read.layout_results[0]
    assert prose["content"].startswith("We measured the reading speed")
    assert block["_text_layer_unread"] is True
    assert [w.code for w in read.warnings] == [WarningCode.TEXT_LAYER_REGION_UNREAD]


def test_scanned_fixture_has_no_text_layer():
    pdf = (FIXTURES / "scanned_sample.pdf").read_bytes()

    read = read_text_layer(pdf, [[_region("text", [50, 50, 950, 950])]])

    assert (read.pages[0].ok, read.pages[0].reason) == (False, "no_text_layer")
    assert read.layout_results[0][0]["_text_layer_unread"] is True
    assert read.unread == {"text": 1}
    assert read.warnings[0].code == WarningCode.TEXT_LAYER_PAGE_UNUSABLE


def test_page_with_nothing_to_read_and_no_text_layer_passes():
    pdf = (FIXTURES / "scanned_sample.pdf").read_bytes()

    read = read_text_layer(pdf, [[_region("image", [50, 50, 950, 950], task="skip")]])

    assert read.pages[0].ok
    assert read.warnings == []


def test_native_author_declarations_in_an_otherwise_empty_image_page_are_read():
    lines = [
        "Corresponding author: A. Example",
        "Competing interests: The authors have no competing interests.",
        "Grant information: The work received support from the Trust.",
    ]
    pdf = build_pdf([PageSpec(_lines(lines))])
    layout = [[_region("image", _paragraph_box(len(lines)), task="skip")]]

    read = read_text_layer(pdf, layout)

    (region,) = read.layout_results[0]
    assert region["label"] == region["task_type"] == "text"
    assert region["content"].splitlines() == lines
    assert read.filled == {"text": 1}
    assert layout[0][0]["label"] == "image"


def test_native_sidebar_preserves_only_separately_boxed_disclosures():
    pdf = build_pdf(
        [
            PageSpec(
                text("Competing interests: None.", 72, 700)
                + text("For more information visit us online.", 72, 640)
                + text("Funding: The Trust supported this work.", 72, 580)
            )
        ]
    )
    layout = [
        [
            _region("aside_text", _paragraph_box(1), task="abandon"),
            _region("aside_text", _paragraph_box(1, top=640), task="abandon"),
            _region("aside_text", _paragraph_box(1, top=580), task="abandon"),
            _region("text", _paragraph_box(1, top=580)),
        ]
    ]

    read = read_text_layer(pdf, layout)

    assert [r["content"] for r in read.layout_results[0]] == [
        "Competing interests: None.",
        "",
        "",
        "Funding: The Trust supported this work.",
    ]


def test_native_sidebar_keeps_a_grant_number_just_above_a_disclosure():
    lines = ["Science Council (grant No. SC202602).", "Competing interests: None."]
    pdf = build_pdf([PageSpec(_lines(lines, step=26))])
    layout = [
        _region("aside_text", _paragraph_box(1, top=top), task="abandon") for top in [700, 674]
    ]

    read = read_text_layer(pdf, [layout])

    assert [r["content"] for r in read.layout_results[0]] == lines


@pytest.mark.parametrize(
    ("lines", "caption"),
    [
        (["Funding: industry", "Conflict of interest: Yes"], False),
        (["Corresponding author: A. Example", "Funding: No funding"], False),
        (["Correspondence: A. Example", "Competing interests: none", "Funding: none"], True),
    ],
)
def test_figure_labels_or_a_captioned_example_remain_an_image(lines, caption):
    contents = _lines(lines)
    regions = [_region("image", _paragraph_box(len(lines)), task="skip")]
    if caption:
        contents += text("Figure 1. Sample disclosure form.", 72, 600)
        regions.append(_region("figure_title", _box(60, 585, 550, 618)))

    read = read_text_layer(build_pdf([PageSpec(contents)]), [regions])

    image = read.layout_results[0][0]
    assert image["label"] == "image"
    assert image["content"] == ""


def test_a_stray_stamp_over_a_scan_is_low_coverage():
    pdf = build_pdf([PageSpec(text("Downloaded from example.org on 1 May 2020", 72, 770, size=7))])
    layout = [
        [
            _region("header", _box(60, 764, 300, 780)),
            _region("text", _box(60, 100, 550, 700)),
        ]
    ]

    read = read_text_layer(pdf, layout)

    assert read.pages[0].reason == "low_coverage"
    assert [region["content"] for region in read.layout_results[0]] == ["", ""]


def test_a_page_of_lettered_charts_is_no_scan():
    """Each panel letter is a region with one glyph; they outnumber the other text."""
    caption = "Fig. 4 (See legend on next page.)"
    contents, regions = text(caption, 72, 100), [_region("figure_title", _box(70, 98, 225, 110))]
    for index, letter in enumerate("ABCDEFGHIJKL"):
        x, y = 72 + 160 * (index % 3), 700 - 140 * (index // 3)
        contents += text(letter, x, y)
        regions.append(_region("figure_title", _box(x - 2, y - 3, x + 12, y + 13)))
        regions.append(_region("chart", _box(x, y - 100, x + 130, y - 5), task="skip"))

    read = read_text_layer(build_pdf([PageSpec(contents)]), [regions])

    assert read.pages[0].ok
    assert read.layout_results[0][0]["content"] == caption


@pytest.mark.parametrize(
    "caption,extra_uncovered,bitmap,keep",
    [
        ("Figure 2. Survey responses by country.", False, (460, 360, 60, 300), True),
        ("Supplemental Figure 2. Survey responses.", False, (460, 360, 60, 300), True),
        # The caption stands on the white margin of the bitmap.
        ("Figure 2. Survey responses by country.", False, (460, 460, 60, 200), True),
        ("Downloaded on Tuesday.", False, (460, 360, 60, 300), False),
        ("Fig. 1. Study design.", True, (460, 360, 60, 300), False),
        ("Figure 2. Survey responses by country.", False, (PAGE_W, PAGE_H), False),
    ],
)
def test_missing_panel_labels_inside_a_bitmap_do_not_erase_its_printed_caption(
    caption, extra_uncovered, bitmap, keep
):
    from tests.document._pdfs import image

    pdf = build_pdf([PageSpec(image(*bitmap) + text(caption, 72, 270))])
    regions = [
        _region("figure_title", _box(80, 310, 280, 400)),
        _region("figure_title", _box(80, 420, 280, 520)),
        _region("figure_title", _box(80, 530, 280, 620)),
        _region("figure_title", _box(60, 265, 530, 290)),
    ]
    if extra_uncovered:
        regions.append(_region("text", _box(60, 100, 550, 170)))
    read = read_text_layer(pdf, [regions])
    assert read.pages[0].reason == (None if keep else "low_coverage")
    assert read.layout_results[0][3]["content"] == (caption if keep else "")
    assert all(not r["content"] for r in read.layout_results[0][:3])


@pytest.mark.parametrize(
    ("line", "reason"), [("Fig. 1 Flow diagram", None), ("Downloaded on Tuesday.", "low_coverage")]
)
def test_a_drawing_with_its_letters_as_outlines_is_no_scan(line, reason):
    """Its boxes hold no text and stand over no image, and not all of them inside the drawing."""
    labels = [
        _region("figure_title", _box(80, 330 + 100 * k, 280, 400 + 100 * k)) for k in range(3)
    ]
    layout = [[*labels, _region("figure_title", _box(60, 265, 530, 290))]]

    read = read_text_layer(build_pdf([PageSpec(text(line, 72, 270))]), layout)

    assert read.pages[0].reason == reason
    assert read.layout_results[0][3]["content"] == ("" if reason else line)


@pytest.mark.parametrize(("lines", "reason"), [(6, None), (2, "low_coverage")])
def test_a_paragraph_beside_a_picture_of_text_is_kept(lines, reason):
    """The text of a screenshot is lost, but not what the paper says about it."""
    from tests.document._pdfs import image

    prose = _PROSE[:lines]
    pdf = build_pdf([PageSpec(image(460, 360, 60, 200) + _lines(prose))])
    pictured = [_region("text", _box(70, 210 + 110 * k, 510, 310 + 110 * k)) for k in range(3)]

    read = read_text_layer(pdf, [[_region("text", _paragraph_box(lines)), *pictured]])

    assert read.pages[0].reason == reason
    assert bool(read.layout_results[0][0]["content"]) is not bool(reason)
    assert all(not region["content"] for region in read.layout_results[0][1:])


@pytest.mark.parametrize(
    "stray",
    [_box(20, 700, 32, 712), _box(0, 700, PAGE_W, PAGE_H)],
    ids=["a line number", "the margin"],
)
def test_an_empty_box_beside_a_table_makes_its_page_no_scan(stray):
    rows = [_TABLE_ROWS[0], *_TABLE_ROWS[1:] * 15]
    content = b"".join(
        text(cell, 100 + 150 * col, 660 - 15 * row)
        for row, cells in enumerate(rows)
        for col, cell in enumerate(cells)
    )
    layout = [
        [_region("text", stray), _region("table", _box(60, 200, 560, 680), task="table")],
        [_region("text", _box(60, 100, 560, 700))],
    ]

    read = read_text_layer(build_pdf([PageSpec(content), PageSpec(text("12", 300, 40))]), layout)

    (empty, table), _ = read.layout_results
    assert [page.reason for page in read.pages] == [None, "low_coverage"]
    assert _cells(table["content"]) == [list(row) for row in rows]
    assert (empty["content"], empty["_text_layer_kind"]) == ("", "unread")


def test_a_table_counts_as_text_only_where_it_was_read():
    from bibr.ocr.text_layer import _text_region_share

    text_box, table = {"label": "text", "content": ""}, {"label": "table", "content": ""}
    assert _text_region_share([[table]]) is None
    assert _text_region_share([[text_box, table]]) == 0
    read = {**table, "content": "<table><tr><td>1</td></tr></table>"}
    assert _text_region_share([[text_box, table, read]]) == 0.5


def test_cid_codes_in_most_regions_are_a_corrupt_text_layer():
    cid = "(cid:12)(cid:15)(cid:3) (cid:7)(cid:9)"
    pdf = build_pdf([PageSpec(text(cid, 72, 700) + text(cid, 72, 600))])
    layout = [[_region("text", _box(60, 690, 550, 716)), _region("text", _box(60, 590, 550, 616))]]

    read = read_text_layer(pdf, layout)

    assert read.pages[0].reason == "corrupt_text"
    assert all(region["_native_gate"] == "usability" for region in read.layout_results[0])


@pytest.mark.parametrize(
    "scan",
    [(PAGE_W, PAGE_H, 0.0, 0.0), (400.0, 500.0, 100.0, 200.0)],
    ids=["page-sized", "cropped-to-the-text-block"],
)
def test_invisible_ocr_layer_over_a_scan_is_not_read(scan):
    from tests.document._pdfs import image

    width, height, x, y = scan
    pdf = build_pdf(
        [PageSpec(image(width, height, x, y) + text("Scanned words", 120, 600, mode=3))]
    )

    read = read_text_layer(pdf, [[_region("text", _box(110, 590, 550, 616))]])

    assert read.pages[0].reason == "invisible_ocr_layer"
    assert read.layout_results[0][0]["content"] == ""


def _invisible_lines(lines: list[str]) -> bytes:
    return b"".join(text(line, 72.0, 700.0 - 14.0 * k, mode=3) for k, line in enumerate(lines))


def test_the_ocr_layer_of_a_scan_is_read_when_asked_for():
    from tests.document._pdfs import image

    pdf = build_pdf([PageSpec(image(PAGE_W, PAGE_H) + _invisible_lines(_PROSE))])
    layout = [[_region("text", _paragraph_box(len(_PROSE)))]]

    unread = read_text_layer(pdf, layout)
    assert unread.pages[0].reason == "invisible_ocr_layer"
    assert unread.ocr_layer_pages == []

    read = read_text_layer(pdf, layout, read_ocr_layer=True)

    assert read.pages[0].ok
    assert read.layout_results[0][0]["content"].startswith("We measured the reading speed")
    assert read.ocr_layer_pages == [1]
    (warning,) = [w for w in read.warnings if w.code == WarningCode.TEXT_LAYER_OCR_LAYER_READ]
    assert "1 scanned page(s)" in warning.message and "(page 1)" in warning.message


def test_invisible_text_without_a_page_sized_image_stays_unread_when_asked_for():
    from tests.document._pdfs import image

    hidden_on_purpose = build_pdf([PageSpec(_invisible_lines(_PROSE))])
    cropped_scan = build_pdf(
        [PageSpec(image(400.0, 500.0, 100.0, 200.0) + _invisible_lines(_PROSE))]
    )
    layout = [[_region("text", _paragraph_box(len(_PROSE)))]]

    for pdf in (hidden_on_purpose, cropped_scan):
        read = read_text_layer(pdf, layout, read_ocr_layer=True)

        assert read.pages[0].reason == "invisible_ocr_layer"
        assert read.layout_results[0][0]["content"] == ""
        assert read.ocr_layer_pages == []
        assert not [w for w in read.warnings if w.code == WarningCode.TEXT_LAYER_OCR_LAYER_READ]


def test_an_ocr_layer_that_does_not_read_as_words_is_still_turned_down():
    from tests.document._pdfs import image

    garbage = ["xq zvk jjw qpx zzk vvq wxj kqz pqv jxw zqk vjx qqz kxv jzq wvx"] * len(_PROSE)
    pdf = build_pdf([PageSpec(image(PAGE_W, PAGE_H) + _invisible_lines(garbage))])

    read = read_text_layer(
        pdf, [[_region("text", _paragraph_box(len(garbage)))]], read_ocr_layer=True
    )

    assert not read.pages[0].ok
    assert read.ocr_layer_pages == []
    assert read.layout_results[0][0]["content"] == ""


def test_the_ocr_layer_warning_folds_page_runs():
    from bibr.ocr.text_layer import _page_ranges

    assert _page_ranges([3]) == "page 3"
    assert _page_ranges([1, 2, 3, 4, 7]) == "pages 1-4, 7"
    assert _page_ranges([5, 2, 1]) == "pages 1-2, 5"


def test_a_little_invisible_text_on_a_born_digital_page_is_read():
    lines = _lines(_PROSE)
    pdf = build_pdf([PageSpec(lines + text("hidden", 72, 760, mode=3))])

    read = read_text_layer(pdf, [[_region("text", _paragraph_box(6))]])

    assert read.pages[0].ok


# --- Gate units and page triage --------------------------------------------------


def test_lexical_profile_leaves_other_scripts_and_short_text_alone():
    assert lexical_profile(["Αυτό είναι ένα ελληνικό κείμενο για τη δοκιμή. " * 10]) == {}
    assert lexical_profile(["Too short to judge."]) == {}
    english = lexical_profile([" ".join(_PROSE)])
    assert english["glued_letter_share"] == 0.0
    assert english["stopword_share"] > 0.2


def test_judge_page_names_the_first_failing_gate():
    assert judge_page(coverage=None, rejected_regions=0, read_regions=0, lexical={}).ok
    low = judge_page(coverage=0.1, rejected_regions=3, read_regions=3, lexical={})
    assert low.reason == "low_coverage"
    one_bad = judge_page(coverage=1.0, rejected_regions=1, read_regions=1, lexical={})
    assert one_bad.ok
    # Little area but most regions covered: one large region without text.
    assert judge_page(
        coverage=0.3, rejected_regions=0, read_regions=3, lexical={}, region_coverage=0.75
    ).ok
    assert (
        judge_page(
            coverage=0.3,
            rejected_regions=0,
            read_regions=1,
            lexical={},
            region_coverage=0.25,
        ).reason
        == "low_coverage"
    )


@pytest.mark.parametrize(
    ("reason", "kind"),
    [
        ("no_text_layer", "scan"),
        ("low_coverage", "scan"),
        ("invisible_ocr_layer", "scan"),
        ("implausible_text", "broken_text_layer"),
        ("corrupt_text", "broken_text_layer"),
    ],
)
def test_page_triage_follows_the_text_layer_verdict(reason, kind):
    from bibr.ocr.pdf_inspection import PdfPageInspection
    from bibr.scan.page_kind import classify_page

    page = PdfPageInspection(
        index=0,
        width=PAGE_W,
        height=PAGE_H,
        crop_box=(0.0, 0.0, PAGE_W, PAGE_H),
        char_count=500,
        text_layer_ok=False,
        text_layer_reason=reason,
    )

    assert classify_page(page, [{"label": "text", "_native_text_used": True}]).value == kind


def test_private_use_code_points_are_dropped_and_counted(monkeypatch):
    from bibr.ocr import text_layer

    monkeypatch.setattr(
        text_layer,
        "_read_text",
        lambda page, bbox: "Jane Doe \ue0a1 and Joe Roe \ue0a1, 2020 \ue001",
    )
    region = _region("text", [0, 0, 1000, 1000])
    # The native-text pass set this region aside for OCR; the text layer reads it.
    region["_native_text_candidate"] = "Jane Doe \ue0a1"
    region["_native_text_rejection_reason"] = "private_use"

    outcome = text_layer._fill_region(object(), region, min_printable_ratio=0.85)

    assert outcome == "filled"
    assert "_native_text_candidate" not in region
    assert "_native_text_rejection_reason" not in region
    assert region["content"] == "Jane Doe  and Joe Roe , 2020 "
    assert region["_private_use_dropped"] == 3


def test_private_use_code_point_inside_a_word_is_dropped_and_counted_separately(monkeypatch):
    from bibr.ocr import text_layer

    monkeypatch.setattr(text_layer, "_read_text", lambda page, bbox: "Ren\ue0a1e Smith, University")
    region = _region("text", [0, 0, 1000, 1000])

    assert text_layer._fill_region(object(), region, min_printable_ratio=0.85) == "filled"
    assert region["content"] == "Rene Smith, University"
    assert (region["_private_use_dropped"], region["_private_use_inside"]) == (1, 1)
    assert region.get("_native_gate") is None


def _fill_with_text_layer(monkeypatch, text, label="text"):
    from bibr.ocr import text_layer

    monkeypatch.setattr(text_layer, "_read_text", lambda page, bbox: text)
    region = _region(label, [0, 0, 1000, 1000])
    return text_layer._fill_region(object(), region, min_printable_ratio=0.85), region


def test_a_rare_unmapped_glyph_is_shown_and_counted_rather_than_losing_the_region(monkeypatch):
    # A glyph with no mapping comes out as a control character. Nothing reads the
    # region after this route, so one of them must not empty a whole abstract.
    text = (
        "The conductivity reached 0.2 W m\x011 K\x011 at room temperature. " + "Plain text. " * 12
    )

    outcome, region = _fill_with_text_layer(monkeypatch, text)

    assert outcome == "filled"
    assert region["content"] == text.replace("\x01", "\ufffd")
    assert region["_unmapped_glyphs"] == 2
    assert region.get("_native_gate") is None


def test_a_mark_stays_where_the_glyph_was_so_a_unit_cannot_read_as_another(monkeypatch):
    _, region = _fill_with_text_layer(monkeypatch, "The flux was 400 W cm\x012 in every run.")

    assert region["content"] == "The flux was 400 W cm\ufffd2 in every run."


def test_a_short_region_may_carry_one_unmapped_glyph(monkeypatch):
    outcome, region = _fill_with_text_layer(monkeypatch, "Jane Doe\x01")

    assert outcome == "filled"
    assert region["content"] == "Jane Doe\ufffd"
    assert region["_unmapped_glyphs"] == 1


def test_many_unmapped_glyphs_still_reject_the_region(monkeypatch):
    # Two in a short paragraph, more than one per hundred characters: a broken font.
    outcome, region = _fill_with_text_layer(monkeypatch, "Sev\x01ral gl\x03phs in a line of text")

    assert outcome == "rejected"
    assert region["_native_gate"] == "usability"
    assert "_unmapped_glyphs" not in region


def test_a_byline_with_a_few_unmapped_accented_letters_is_read(monkeypatch):
    # A font that maps every letter but its accented ones: two marks in a short
    # byline, more than one per hundred characters but never side by side.
    text = "Bria Mol\x03n Daresq, Tomo Vel\x04zquar Pirn, Ulla Sendrovik"

    outcome, region = _fill_with_text_layer(monkeypatch, text)

    assert outcome == "filled"
    assert region["content"] == text.replace("\x03", "�").replace("\x04", "�")
    assert region["_unmapped_glyphs"] == 2


def test_unmapped_glyphs_side_by_side_still_reject_a_short_region(monkeypatch):
    # Two marks next to each other are a run of a broken font, not single letters.
    text = "Bria Mol\x03\x04n Daresq, Tomo Velquar Pirn, Ulla Sendrovik"

    outcome, region = _fill_with_text_layer(monkeypatch, text)

    assert outcome == "rejected"
    assert "_unmapped_glyphs" not in region


def test_sparse_unmapped_glyphs_are_capped_at_one_per_twenty_characters(monkeypatch):
    # Three single marks in 45 characters: more than one per twenty.
    text = "Bria Mol\x03n Dar\x04sq, Tomo Vel\x05zquar Pirn, Ulla"

    outcome, region = _fill_with_text_layer(monkeypatch, text)

    assert outcome == "rejected"
    assert "_unmapped_glyphs" not in region


def test_sparse_unmapped_glyphs_do_not_excuse_a_long_paragraph(monkeypatch):
    # A body font whose one ligature is unmapped shows a single mark every few
    # words: a short line may carry that many, a paragraph may not.
    sentence = "the e\x0ecient trombel of the varnish was quolid by the glarven plats. "
    text = (sentence * 4).strip()
    assert len(text) > 200 and text.count("\x0e") > len(text) // 100

    outcome, region = _fill_with_text_layer(monkeypatch, text)

    assert outcome == "rejected"
    assert "_unmapped_glyphs" not in region


def test_isolated_marks_preserve_a_long_byline_without_loosening_word_internal_gate(monkeypatch):
    text = "Lina Morn a,b, Dara M. Stewart \x01 b, Kai J. Romero c, " * 5
    assert len(text) > 200 and text.count("\x01") > len(text) // 100

    outcome, region = _fill_with_text_layer(monkeypatch, text)

    assert outcome == "filled"
    assert region["content"] == text.replace("\x01", "�")
    assert region["_unmapped_glyphs"] == 5
    damaged = text.replace("Stewart \x01", "Stew\x01rt", 1)
    assert _fill_with_text_layer(monkeypatch, damaged)[0] == "rejected"


def test_a_long_byline_keeps_its_names_when_the_font_lacks_the_raised_marks(monkeypatch):
    # The page prints an empty box behind the names: the font has no raised 4 to 9.
    text = "Lina Morn¹, Dara M. Stewart\x01, Kai J. Romero², Ada Reed\x03,\r\nBen Heron³, " * 4
    assert len(text) > 200 and text.count("\x01") + text.count("\x03") > len(text) // 100

    outcome, region = _fill_with_text_layer(monkeypatch, text)

    assert outcome == "filled"
    assert region["content"] == text.replace("\x01", "�").replace("\x03", "�")
    # Two side by side are a run of letters in a broken font.
    doubled = text.replace("Stewart\x01", "Stewart\x01\x03", 1)
    assert _fill_with_text_layer(monkeypatch, doubled)[0] == "rejected"


def test_marking_does_not_excuse_the_other_usability_gates(monkeypatch):
    text = "(cid:12) (cid:13) a line that a broken font left behind in the layer \x01"

    outcome, region = _fill_with_text_layer(monkeypatch, text)

    assert outcome == "rejected"
    assert "_unmapped_glyphs" not in region


def test_a_formula_with_an_unmapped_glyph_stays_unread(monkeypatch):
    # A control character in a formula is usually a math symbol, and the result
    # would read as another formula.
    outcome, region = _fill_with_text_layer(monkeypatch, "x = \x0f + y", label="display_formula")

    assert outcome == "rejected"
    assert region["_native_gate"] == "usability"


def test_whitespace_controls_are_not_unmapped_glyphs(monkeypatch):
    outcome, region = _fill_with_text_layer(monkeypatch, "Plain words\r\non two lines\there.")

    assert outcome == "filled"
    assert "_unmapped_glyphs" not in region


def test_unmapped_glyphs_are_reported_for_the_document():
    from bibr.ocr.text_layer import _unmapped_glyph_warning

    assert _unmapped_glyph_warning(0) is None
    warning = _unmapped_glyph_warning(3)
    assert warning.code == WarningCode.TEXT_LAYER_GLYPHS_UNMAPPED
    assert warning.message.startswith("3 glyph(s)")


def test_drop_private_use_counts_the_ones_inside_a_word():
    from bibr.ocr.text_layer import _drop_private_use

    assert _drop_private_use("plain text") == ("plain text", 0, 0)
    assert _drop_private_use("a \ue000 b") == ("a  b", 1, 0)
    assert _drop_private_use("\ue000x") == ("x", 1, 1)
    assert _drop_private_use("end\ue000") == ("end", 1, 0)
    assert _drop_private_use("fi\ue001nd \ue002.") == ("find .", 2, 1)


def _page_verdicts(*verdicts: tuple[bool | None, str | None]):
    """A file state whose inspected pages carry the given ``(text_layer_ok, reason)`` verdicts."""
    from types import SimpleNamespace

    from bibr.ocr.pdf_inspection import PdfPageInspection

    pages = [
        PdfPageInspection(
            index=number,
            width=PAGE_W,
            height=PAGE_H,
            crop_box=(0.0, 0.0, PAGE_W, PAGE_H),
            char_count=0,
            text_layer_ok=ok,
            text_layer_reason=reason,
        )
        for number, (ok, reason) in enumerate(verdicts)
    ]
    return SimpleNamespace(pdf_inspection=SimpleNamespace(pages=pages))


def test_page_verdict_summary_counts_the_failed_pages_by_reason():
    from bibr.ocr.text_layer import page_verdict_summary

    fs = _page_verdicts(
        (False, "no_text_layer"),
        (False, "no_text_layer"),
        (False, "corrupt_text"),
        (True, None),
        (None, None),  # never judged: not counted in either part
    )

    assert page_verdict_summary(fs) == (
        "2 of 4 pages: no text layer (a scanned page); "
        "1 of 4 pages: most of its text is corrupt (a broken font encoding)"
    )


def test_page_verdict_summary_is_empty_without_a_failed_page():
    from types import SimpleNamespace

    from bibr.ocr.text_layer import page_verdict_summary

    assert page_verdict_summary(_page_verdicts((True, None), (True, None))) == ""
    assert page_verdict_summary(_page_verdicts()) == ""
    assert page_verdict_summary(SimpleNamespace(pdf_inspection=None)) == ""
    assert page_verdict_summary(SimpleNamespace()) == ""


# --- A scan's OCR layer read in place of a refusal ---------------------------------


def _verdicts(*reasons, filled=0, regions=4):
    from bibr.ocr.text_layer import TextLayerPage, TextLayerRead

    layout = [[{"label": "text", "content": "words" if k < filled else ""} for k in range(regions)]]
    pages = [TextLayerPage(k, reason is None, reason) for k, reason in enumerate(reasons)]
    return TextLayerRead(layout_results=layout, pages=pages, warnings=[])


@pytest.mark.parametrize(
    ("reasons", "filled", "refused"),
    [
        (("invisible_ocr_layer",), 0, True),
        (("invisible_ocr_layer", "no_text_layer", None), 1, True),
        (("invisible_ocr_layer", "low_coverage"), 0, True),
        # Read well enough: nothing is refused.
        (("invisible_ocr_layer", None), 2, False),
        # A scan with no OCR layer has none to read.
        (("no_text_layer",), 0, False),
        # A font with no usable text is never read from a layer instead.
        (("invisible_ocr_layer", "corrupt_text"), 0, False),
        (("invisible_ocr_layer", "implausible_text"), 0, False),
    ],
)
def test_only_a_file_refused_for_its_scans_falls_back_to_their_ocr_layer(reasons, filled, refused):
    from bibr.ocr.text_layer import _refused_for_its_ocr_layer

    assert _refused_for_its_ocr_layer(_verdicts(*reasons, filled=filled), 0.5) is refused


def _fallback_inputs(min_success_rate=0.5):
    from types import SimpleNamespace

    from tests.document._pdfs import image

    pdf = build_pdf([PageSpec(image(PAGE_W, PAGE_H) + _invisible_lines(_PROSE))])
    layout = [[_region("text", _paragraph_box(len(_PROSE)))]]
    fs = SimpleNamespace(pdf_bytes=pdf, layout_results=layout, page_indices=None)
    settings = SimpleNamespace(
        ocr=SimpleNamespace(min_success_rate=min_success_rate, native_text_min_printable_ratio=0.85)
    )
    return fs, settings, read_text_layer(pdf, layout)


def test_a_refused_scan_is_read_from_its_ocr_layer_with_a_warning_that_says_so():
    from bibr.ocr.text_layer import _read_ocr_layer_instead

    fs, settings, first = _fallback_inputs()
    assert first.pages[0].reason == "invisible_ocr_layer"

    read, refusal = _read_ocr_layer_instead(fs, settings, first)

    assert refusal is None
    region = read.layout_results[0][0]
    assert region["content"].startswith("We measured the reading speed")
    assert "_text_layer_unread" not in region
    (warning,) = [w for w in read.warnings if w.code == WarningCode.TEXT_LAYER_OCR_LAYER_READ]
    assert warning.message.endswith("would otherwise be refused as a scan (scan_needs_ocr)")
    assert not [w for w in read.warnings if w.code == WarningCode.TEXT_LAYER_PAGE_UNUSABLE]


def test_no_fallback_when_files_are_never_refused():
    from bibr.ocr.text_layer import _read_ocr_layer_instead

    fs, settings, first = _fallback_inputs(min_success_rate=0.0)

    assert _read_ocr_layer_instead(fs, settings, first) == (first, None)


def test_lexicon_word_share_needs_enough_words():
    from bibr.ocr.text_layer_quality import lexicon_word_share

    assert lexicon_word_share(["the cat sat on a mat"]) is None
    assert lexicon_word_share(_PROSE) == 1.0
    nonsense = ["the sontraine of eotrasin and the nirostae in the tesorian onstrel"] * 8
    assert lexicon_word_share(nonsense) < 0.6
    # Korean runs its words together: a lexicon lookup cannot judge it.
    assert lexicon_word_share(["가나다라 마바사아 자차카타 파하가나"] * 30) is None


# Sentences written for these tests in languages outside the broad lexicon set.
_POLISH = (
    "Badanie objęło grupę studentów, którzy przez cały rok uczyli się według nowego "
    "programu. Wyniki pokazują, że uczniowie lepiej rozumieją tekst i chętniej czytają "
    "książki w domu. Nauczyciele zauważyli także większą aktywność podczas zajęć. "
) * 2
_SWEDISH = (
    "Studien omfattade elever som under ett helt år arbetade med det nya programmet i "
    "skolan. Resultaten visar att eleverna förstår texten bättre och läser fler böcker "
    "hemma än tidigare. Lärarna såg också att eleverna var mer aktiva under lektionerna. "
) * 2
_TURKISH = (
    "Çalışmaya yeni programla bir yıl boyunca ders gören öğrenciler katıldı ve sonuçlar "
    "incelendi. Sonuçlar öğrencilerin metni daha iyi anladığını ve evde daha çok kitap "
    "okuduğunu gösteriyor. Öğretmenler ayrıca derslerde daha fazla katılım gördü. "
) * 2
_CZECH = (
    "Studie zahrnula žáky, kteří celý rok pracovali podle nového programu ve škole. "
    "Výsledky ukazují, že žáci lépe rozumějí textu a doma čtou více knih než dříve. "
    "Učitelé také viděli, že žáci byli během hodin aktivnější a chodili častěji. "
) * 2


@pytest.mark.parametrize(
    "layer",
    [
        # One Greek letter names Greek, and Greek alone must not judge the text.
        _POLISH + " Współczynnik α wynosił 0,05.",
        _SWEDISH + " Koefficienten β var 0,05.",
        _TURKISH + " Örnekler 5 μm kalınlığındaydı.",
        # An invented author, before the text, with a letter only Polish writes.
        "Łubor Kwast. " + _CZECH,
    ],
    ids=["polish", "swedish", "turkish", "czech"],
)
def test_lexicon_word_share_judges_every_language_the_text_names(layer):
    from bibr.ocr.text_layer_quality import MIN_LEXICON_WORD_SHARE, lexicon_word_share

    assert lexicon_word_share([layer]) >= MIN_LEXICON_WORD_SHARE


def test_lexicon_word_share_loads_no_lexicon_once_the_share_is_enough(monkeypatch):
    # An English layer, with two invented names en does not know: en alone
    # brings the share over the threshold, so no other lexicon is loaded.
    import wordfreq

    from bibr.ocr.text_layer_quality import MIN_LEXICON_WORD_SHARE, lexicon_word_share

    consulted: set[str] = set()
    zipf = wordfreq.zipf_frequency

    def spy(word, lang, *args, **kwargs):
        consulted.add(lang)
        return zipf(word, lang, *args, **kwargs)

    monkeypatch.setattr(wordfreq, "zipf_frequency", spy)
    layer = [*_PROSE, "as Brisko Vandemeer and Tolgrin Quessaby wrote."]

    share = lexicon_word_share(layer, enough=MIN_LEXICON_WORD_SHARE)

    assert share >= MIN_LEXICON_WORD_SHARE
    assert consulted == {"en"}
    # Below the threshold every lexicon is consulted, so the share is exact.
    nonsense = ["the sontraine of eotrasin and the nirostae in the tesorian onstrel"] * 8
    assert lexicon_word_share(nonsense, enough=MIN_LEXICON_WORD_SHARE) == lexicon_word_share(
        nonsense
    )


def test_recover_unmapped_ligatures_uses_document_vocabulary_and_skips_tables():
    from bibr.ocr.text_layer import TextLayerRead, _recover_unmapped_ligatures

    result = TextLayerRead(
        layout_results=[
            [
                {
                    "label": "text",
                    "content": "The main effect and high efficacy were clear. "
                    "Later we saw an e\ufffdect on self-e\ufffdcacy and 0\ufffd6 at Ume\ufffda.",
                },
                {
                    "label": "table",
                    "_text_layer_table": True,
                    "content": "<table><tr><td>e\ufffdect</td></tr></table>",
                },
            ]
        ],
        pages=[],
        warnings=[],
        unmapped_glyphs=4,
    )
    recovered = _recover_unmapped_ligatures(result)
    assert recovered == 2
    text_out = result.layout_results[0][0]["content"]
    assert "an effect on self-efficacy" in text_out
    assert "0\ufffd6" in text_out
    assert "Ume\ufffda" in text_out
    assert "e\ufffdect" in result.layout_results[0][1]["content"]


def test_table_cells_render_pdfium_hyphen_without_changing_math_minus():
    from bibr.ocr.text_layer_tables import build_table_grid

    chars = _glyphs("well\ufffe", 0, 0) + _glyphs("−2", 150, 0)
    assert build_table_grid(chars) == (
        "<table><tr><td>well-</td><td>−2</td></tr></table>",
        [["well-", "−2"]],
    )


def test_table_words_replace_pdfium_hyphen_inside_multi_char_tokens():
    from bibr.ocr.text_layer_tables import _words

    chars = [("p\ufffevalue", 10.0, 10.0, 40.0, 20.0)]
    assert [w.text for w in _words(chars, height=10.0, width=10.0)] == ["p-value"]


def test_table_words_keep_baseline_punctuation_attached_to_tall_glyphs():
    from bibr.ocr.text_layer_tables import _words

    # Lowercase x-height is 5.9, while digits are ~7.6 tall and '.' is 1.1 tall at the baseline:
    # the centre delta (~3.2) exceeds 0.5 * 5.9, but '.' vertically overlaps the adjacent digits.
    chars = [
        ("0", 10.0, 100.0, 16.0, 107.6),
        (".", 17.8, 106.4, 19.0, 107.6),
        ("1", 20.5, 100.0, 26.0, 107.6),
        ("9", 27.0, 100.0, 33.0, 107.6),
        (" ", 33.5, 107.5, 34.0, 107.6),
        (".", 40.0, 106.4, 41.2, 107.6),
        ("0", 43.0, 100.0, 49.0, 107.6),
        ("5", 50.0, 100.0, 56.0, 107.6),
    ]
    assert [w.text for w in _words(chars, height=5.9, width=5.4)] == ["0.19", ".05"]


def test_table_words_keep_two_ones_together_among_low_letters():
    from bibr.ocr.text_layer_tables import _words

    # The glyphs of "(11.3)" in a Dove paper. The narrow boxes of the ones leave 5.3 units
    # between them, more than the 4.8 at which a word ends in this table.
    chars = [
        ("(", 549.2, 420.7, 552.5, 430.1),
        ("1", 555.3, 420.8, 556.5, 427.8),
        ("1", 561.8, 420.8, 563.1, 427.8),
        (".", 566.3, 426.7, 567.9, 427.9),
        ("3", 569.4, 420.7, 574.1, 427.9),
        (")", 575.3, 420.7, 578.5, 430.1),
    ]
    assert [w.text for w in _words(chars, height=6.54, width=5.98)] == ["(11.3)"]


@pytest.mark.parametrize(
    ("first", "second", "start", "words"),
    [
        ("1", "1", 561.8, ["11"]),
        ("1", "1", 563.5, ["1", "1"]),
        ("l", "l", 561.8, ["l", "l"]),
        ("1", "l", 561.8, ["1", "l"]),
    ],
    ids=["one number", "next column", "letters", "digit and letter"],
)
def test_table_words_give_only_digits_the_wider_gap(first, second, start, words):
    from bibr.ocr.text_layer_tables import _words

    chars = [(first, 555.3, 420.8, 556.5, 427.8), (second, start, 420.8, start + 1.3, 427.8)]
    assert [w.text for w in _words(chars, height=6.54, width=5.98)] == words


_BREAK = [("\r", 789.9, 771.3, 789.9, 771.3), ("\n", 789.9, 771.3, 789.9, 771.3)]


@pytest.mark.parametrize(
    ("chars", "height", "text", "markup"),
    [
        (
            [("χ", 384.82, 721.45, 391.4, 728.67), ("²", 391.57, 719.07, 395.44, 722.81)],
            7.23,
            "χ²",
            "χ²",
        ),
        (
            [("χ", 140.77, 377.72, 146.21, 384.62), ("2", 146.73, 373.86, 150.37, 378.52)],
            6.64,
            "χ2",
            "χ<sup>2</sup>",
        ),
        (
            [("R", 115.61, 833.04, 121.31, 839.22), ("2", 122.05, 830.92, 125.97, 835.0)],
            6.01,
            "R2",
            "R<sup>2</sup>",
        ),
        (
            [
                ("χ", 789.28, 767.01, 795.08, 773.3),
                *_BREAK,
                ("2", 794.91, 763.06, 798.83, 767.14),
                *_BREAK,
            ],
            6.12,
            "χ2",
            "χ<sup>2</sup>",
        ),
    ],
    ids=["PLOS", "BMC", "Cambridge", "Cambridge, line break"],
)
def test_table_words_keep_a_raised_digit_with_its_letter(chars, height, text, markup):
    """It overlaps a low letter such as χ by less than half, or pdfium breaks the line there."""
    from bibr.ocr.text_layer_tables import _words

    scripts = {g[1:]: SUP for g in chars if g[0] == "2"}

    words = _words(chars, height=height, width=0.92 * height, script_by_box=scripts)

    assert [w.text for w in words] == [text]
    assert (words[0].html_text or words[0].text) == markup


@pytest.mark.parametrize(
    ("between", "digit", "style"),
    [
        ([(" ", 391.5, 728.7, 391.5, 728.7)], ("2", 391.57, 719.07, 395.44, 722.81), SUP),
        ([], ("2", 396.0, 719.07, 399.9, 722.81), SUP),
        (_BREAK, ("2", 391.57, 719.07, 395.44, 722.81), 0),
        (_BREAK, ("2", 391.57, 710.1, 395.44, 713.9), SUP),
        (_BREAK, ("2", 391.57, 729.3, 395.44, 733.1), SUP),
    ],
    ids=["a space", "a gap", "not raised", "the row above", "the row below"],
)
def test_table_words_take_only_a_raised_digit_right_beside_a_letter(between, digit, style):
    from bibr.ocr.text_layer_tables import _words

    chars = [("χ", 384.82, 721.45, 391.4, 728.67), *between, digit]

    words = _words(chars, height=7.23, width=6.62, script_by_box={digit[1:]: style})

    assert [w.text for w in words] == ["χ", "2"]


def test_table_words_keep_a_high_comma_with_its_number():
    from bibr.ocr.text_layer_tables import _words

    # The glyphs of "3,61" in a table where most letters are low. The comma is higher than half
    # of them and hangs below the digits.
    chars = [
        ("3", 241.7, 138.9, 246.9, 145.2),
        (",", 247.6, 143.9, 250.2, 147.2),
        ("6", 251.8, 138.9, 257.0, 145.2),
        ("1", 258.2, 138.9, 261.0, 145.2),
    ]
    assert [w.text for w in _words(chars, height=6.23, width=8.8)] == ["3,61"]
    # A comma of the next line stays there.
    below = (",", 247.6, 155.9, 250.2, 159.2)
    assert [w.text for w in _words([chars[0], below], height=6.23, width=8.8)] == ["3", ","]


@pytest.mark.parametrize("edge", [79.5, 83.0])
def test_a_table_keeps_the_points_of_a_last_row_that_its_box_cuts(edge):
    from bibr.ocr.text_layer import _fill_region, _PageText

    # The last row stands at 74 to 84 with its points at the foot. The star of the note below
    # it is as small. The box of the "§" is broken: it covers the row and the note.
    small = {".": (8.5, 10.2), "*": (0.0, 3.0), "§": (-40.0, 60.0)}
    glyphs = _table_glyphs(_SMALL_TABLE) + _glyphs("§", 440, 64) + _glyphs("*p", 100, 90)
    chars = [
        (ch, (x0, y0 + small[ch][0], x1, y0 + small[ch][1]) if ch in small else (x0, y0, x1, y1))
        for ch, x0, y0, x1, y1 in glyphs
    ]
    page = _PageText(0, (0, 0, 595, 842), 0, len(chars), False, [], chars, [])
    region = _region("table", [90, 5, 450, edge], task="table")

    assert _fill_region(page, region, min_printable_ratio=0.85) == "filled"

    assert " ".join(_cells(region["content"])[-1]) == "G3 12 0.93 0.14 §"


def test_detached_decimal_point_only_joins_in_numeric_cells():
    from bibr.ocr.text_layer_tables import _cell_text

    assert _cell_text([". 69"]) == ".69"
    assert _cell_text([". 002"]) == ".002"
    assert _cell_text([". 05*"]) == ".05*"
    assert _cell_text(["< . 001"]) == "< .001"
    assert _cell_text(["p = . 16"]) == "p = .16"
    assert _cell_text(["−. 05"]) == "−.05"
    assert _cell_text(["(. 69)"]) == "(.69)"
    assert _cell_text([". 05", "(. 02)"]) == ".05 (.02)"
    assert _cell_text(["Note. 69"]) == "Note. 69"
    assert _cell_text([". 69 patients"]) == ". 69 patients"
    assert _cell_text([".", "69"]) == ". 69"
    assert _cell_text(["2 . 36-month child behavior"]) == "2 . 36-month child behavior"
    assert _cell_text(["(Martin et al . 2020)"]) == "(Martin et al . 2020)"
