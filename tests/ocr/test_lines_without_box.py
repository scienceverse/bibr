"""Printed lines that no layout box holds, on made-up pages."""

import ctypes
import io

import pypdfium2
import pypdfium2.raw as pdfium_raw
import pytest

from bibr.ocr.lines_without_box import _Page, _take_up
from bibr.ocr.pdf_inspection import PdfInspection, inspect_pdf

WIDTH, HEIGHT = 500.0, 700.0
LEFT, RIGHT = 60.0, 300.0
USUAL = {"x": LEFT, "to": RIGHT, "step": 14.0, "font": "Helvetica", "size": 10.0, "part": 1.0}
BOLD, ITALIC = {"font": "Helvetica-Bold"}, {"font": "Helvetica-Oblique"}


def _draw(doc, page, words: str, baseline: float, how: dict) -> float:
    """Print the words and return their right edge. A "|" at the end fills the line."""
    x, size = how["x"], how["size"]
    loaded = pdfium_raw.FPDFText_LoadStandardFont(doc.raw, how["font"].encode())
    parts = words[:-1].split() if words.endswith("|") else [words]
    texts, widths = [], []
    for part in parts:
        text = pdfium_raw.FPDFPageObj_CreateTextObj(doc.raw, loaded, ctypes.c_float(size))
        encoded = (part + "\0").encode("utf-16-le")
        wide = ctypes.cast(ctypes.c_char_p(encoded), ctypes.POINTER(ctypes.c_ushort))
        pdfium_raw.FPDFText_SetText(text, wide)
        edges = [ctypes.c_float() for _ in range(4)]
        pdfium_raw.FPDFPageObj_GetBounds(text, *edges)
        texts.append(text)
        widths.append(edges[2].value)
    space = (how["to"] - x - sum(widths)) / (len(parts) - 1) if len(parts) > 1 else 0.0
    assert 0.0 <= space < size
    for text, width in zip(texts, widths, strict=True):
        pdfium_raw.FPDFPageObj_Transform(text, 1, 0, 0, 1, x, HEIGHT - baseline)
        pdfium_raw.FPDFPage_InsertObject(page.raw, text)
        x += width + space
    return x - space


def _inspect(rows: list[tuple], turn: int = 0) -> PdfInspection:
    """Read a page with these lines.

    A row is (box, words) with, if need be, the left edge "x", the right edge "to" of a full
    line, the "step" from the line before, "font", "size" and the "part" of the line that the
    box holds. The box is a label, and a number where a page has several boxes with this
    label. "" is a line without a box.
    """
    doc = pypdfium2.PdfDocument.new()
    page = doc.new_page(WIDTH, HEIGHT)
    boxes: dict[str, list[tuple]] = {}
    baseline = 100.0
    for box, words, *more in rows:
        how = {**USUAL, **(more[0] if more else {})}
        baseline += how["step"]
        x, size = how["x"], how["size"]
        right = _draw(doc, page, words, baseline, how)
        if box:
            right = x + how["part"] * (right - x)
            edges = (x, baseline - 0.8 * size, right, baseline + 0.3 * size)
            boxes.setdefault(box, []).append(edges)
    page.set_rotation(turn)
    pdfium_raw.FPDFPage_GenerateContent(page.raw)
    page.close()
    file = io.BytesIO()
    doc.save(file)
    doc.close()
    regions = []
    for name, parts in boxes.items():
        x0, y0, x1, y1 = (f(p[k] for p in parts) for k, f in enumerate((min, min, max, max)))
        bbox = [1000 * x0 / WIDTH, 1000 * y0 / HEIGHT, 1000 * x1 / WIDTH, 1000 * y1 / HEIGHT]
        regions.append({"label": name.rstrip(" 0123456789"), "task_type": "text", "bbox_2d": bbox})
    return inspect_pdf(
        file.getvalue(),
        [regions],
        fill_native_text=True,
        include_outline=False,
        include_ref_geometry=True,
        min_chars=3,
        min_printable_ratio=0.85,
    )


def _boxes(pages: PdfInspection) -> list[tuple[str, str]]:
    """The label and the text of each box."""
    return [(region["label"], region.get("content") or "") for region in pages.layout_results[0]]


def _read(rows: list[tuple]) -> list[tuple[str, str]]:
    pages = _inspect(rows)
    assert not pages.component_errors
    return _boxes(pages)


def _texts(rows: list[tuple]) -> list[str]:
    texts: dict[str, list[str]] = {}
    for box, words, *_how in rows:
        texts.setdefault(box, []).append(words.rstrip("|"))
    return ["\r\n".join(lines) for lines in texts.values()]


def _goes(above: list[tuple], line: tuple, below: list[tuple]) -> str:
    """Where a line without a box goes that stands between two texts."""
    read = _read([*above, ("", *line), *below])
    places = {"heading": "heading", "above": above and above[-1][0], "below": below and below[0][0]}
    texts = [text for _label, text in read]
    if texts == _texts([*above, *below]):
        return "nowhere"
    place = next(
        (
            name
            for name, box in places.items()
            if box and texts == _texts([*above, (box, *line), *below])
        ),
        str(read),
    )
    if place == "heading":
        assert read[len(_texts(above))][0] == "paragraph_title"
    return place


# A paragraph that goes on, one that is over, and two that follow: indented and not.
FULL = [
    ("text", "The boats were counted from the shore of the lake|"),
    ("text", "by two people, who wrote the numbers on a sheet|"),
    ("text", "and showed it to each other in the evening when|"),
]
DONE = [*FULL, ("text", "the work was over.")]
FLUSH = [
    ("text 2", "The second count was in winter, when the boats|"),
    ("text 2", "were in the harbour and nobody was on the lake|"),
    ("text 2", "for many weeks."),
]
INDENTED = [(*FLUSH[0], {"x": 74}), *FLUSH[1:]]
REST = [
    ("text 2", "were in the harbour and nobody was on the lake|"),
    ("text 2", "for many weeks, and the third one in spring."),
]
# Entries of a list of references.
ENTRY = [
    ("reference_content", "Muster, A., & Beispiel, B. (2019). Boats on lakes|"),
    ("reference_content", "and how to count them. Journal of Lakes, 11(1),|", {"x": 90}),
]
ENTRY_2 = [
    ("reference_content 2", "Specimen, C. (2020). Harbours in the winter and|"),
    ("reference_content 2", "their boats. Journal of Lakes, 12(2), 20-31.", {"x": 90}),
]
ENDED = [
    ENTRY[0],
    ("reference_content", "and how to count them on a big and a small lake.|", {"x": 90}),
]
TITLE = [("paragraph_title", "How the boats were counted on the first day of|", BOLD)]
SHORT_TITLE = [("paragraph_title", "Methods", {**BOLD, "step": 24})]


def _set(rows: list[tuple], how: dict, first: dict | None = None) -> list[tuple]:
    """The rows in another print, the first one also with another place."""
    changed = [(box, words, {**(more[0] if more else {}), **how}) for box, words, *more in rows]
    changed[0][2].update(first or {})
    return changed


@pytest.mark.parametrize(
    ("above", "line", "below", "goes"),
    [
        pytest.param(FULL, ("the work was over.",), INDENTED, "above", id="last line"),
        pytest.param(DONE, INDENTED[0][1:], REST, "below", id="first line"),
        pytest.param(DONE, FLUSH[0][1:], REST, "below", id="first line that is not indented"),
        pytest.param(
            [*ENTRY, ("reference_content", "180-192.", {"x": 90})],
            ("https://doi.org/10.1000/lakes.2019.0180", {"x": 90}),
            ENTRY_2,
            "above",
            id="link of a reference",
        ),
        pytest.param(ENTRY, ENTRY_2[0][1:], ENTRY_2[1:], "below", id="first line of a reference"),
        pytest.param(
            FULL, (FLUSH[0][1], {"x": 67}), REST, "below", id="small indent after a full line"
        ),
        pytest.param(
            FULL, ("Monday was over.", {"x": 63}), FLUSH, "above", id="too small for an indent"
        ),
        pytest.param(
            [*FULL, ("text", "the work was done by all the people of the lake|", {"to": 288})],
            ("Monday was over.",),
            FLUSH,
            "above",
            id="after a line that is nearly full",
        ),
        pytest.param(
            [*FULL, ("text", "the work was done by all people of the lake|", {"to": 266})],
            FLUSH[0][1:],
            REST,
            "below",
            id="after a line that is not full",
        ),
        pytest.param(
            [("text", "The boats were counted.")],
            FLUSH[0][1:],
            REST,
            "below",
            id="after a text of one short line",
        ),
        pytest.param(
            [("text", "Boats of the lake")],
            ("and those that were in the harbour on this day.",),
            FLUSH,
            "above",
            id="goes on in lower case",
        ),
        pytest.param(
            [("text", "Boats of the lake")],
            ("Monday was over.",),
            INDENTED,
            "above",
            id="above a text that is whole",
        ),
        pytest.param(
            [*FULL, ("text", "so.")],
            INDENTED[0][1:],
            REST,
            "below",
            id="begins where the line above ends",
        ),
        pytest.param(
            FULL, (FLUSH[0][1], {"step": 18}), REST, "below", id="closer to the text below"
        ),
        pytest.param(FULL, ("Monday was over.", {"step": 15}), FLUSH, "above", id="hardly closer"),
        pytest.param(FULL, ("Monday was over.", {"step": 19.5}), [], "above", id="wide space"),
        pytest.param(FULL, ("Monday was over.", {"step": 23}), [], "nowhere", id="too far away"),
        pytest.param(FULL[:1], ("by two people.", {"step": 17}), [], "above", id="usual space"),
        pytest.param(FULL, ("Monday was over.", {"size": 8}), [], "nowhere", id="other size"),
        pytest.param(DONE, ("Nobody was there.",), [], "above", id="only one text"),
        pytest.param(
            ENTRY[:1],
            ("Journal of Lakes, 11(1), 180-192, and on the page|", {"x": 90}),
            [("reference_content 2", "https://doi.org/10.1000/lakes.2019.0180", {"x": 90})],
            "above",
            id="in the middle of a reference",
        ),
        pytest.param(
            [("paragraph_title", "References", BOLD)],
            ("(2021). Harbours.",),
            ENTRY_2,
            "nowhere",
            id="above a reference that is whole",
        ),
        pytest.param(
            [],
            ("Anna Muster and Bert Beispiel", {"x": 90}),
            [
                ("text", "with all the people of the lake", {"x": 84}),
                ("text", "and of the harbour", {"x": 120}),
            ],
            "below",
            id="first of three lines in the middle",
        ),
        pytest.param(FULL, ("(29a-c)", {"x": 262}), [], "nowhere", id="number of a formula"),
        pytest.param(FULL, ("Monday was over.", {"x": 200}), [], "above", id="on the right"),
        pytest.param(FULL, ("1001",), [], "nowhere", id="number of a line"),
        pytest.param(FULL, ("28521452",), [], "above", id="other number"),
        pytest.param(
            ENTRY[:1],
            ("Journal of Lakes, 11(1), 180-192.", {"x": 90}),
            ENTRY_2,
            "above",
            id="end of a reference",
        ),
        pytest.param(
            [
                *_set(FULL, {"step": 28}),
                ("text 3", "The last one was counted on a Monday in autumn|", {"step": 40}),
            ],
            ("by two people.", {"step": 28}),
            [],
            "above",
            id="wide space on the whole page",
        ),
        pytest.param(
            [
                ("text 3", "Another column|", {"x": 330, "to": 405, "step": 64}),
                ("text 3", "with three lines|", {"x": 330, "to": 405}),
                ("text 3", "of this page", {"x": 330}),
                *_set(FULL, {}, {"step": -78}),
            ],
            ("Monday was over.",),
            FLUSH,
            "above",
            id="another column",
        ),
        pytest.param(
            [
                (
                    "abstract",
                    "The boats were counted from the shore of the lake by two people, who|",
                    {"to": 420},
                ),
                (
                    "abstract",
                    "wrote the numbers on a sheet and showed it to each other in the evening|",
                    {"to": 420},
                ),
                (
                    "abstract",
                    "when the work was over and nobody was on the lake for many weeks, so|",
                    {"to": 420},
                ),
                *_set(FULL, {}, {"step": 30}),
            ],
            ("Monday was over.",),
            FLUSH,
            "above",
            id="below a text over two columns",
        ),
        pytest.param(
            DONE,
            ("Two people counted the boats on the lake and|",),
            [("text 2", "Bert Beispiel wrote the numbers on a sheet.")],
            "below",
            id="as wide as the text",
        ),
        pytest.param(FULL, ("so.",), [], "nowhere", id="too few signs"),
        pytest.param(
            [("footnote", "Boats of the lake and of the harbour.")],
            ("Lake" + " " * 16 + "River",),
            [],
            "nowhere",
            id="words far apart",
        ),
        pytest.param(TITLE, FLUSH[0][1:], REST, "below", id="other print than the heading"),
        pytest.param(TITLE, ("Winter", BOLD), FLUSH, "above", id="second line of a heading"),
        pytest.param(TITLE, ("the winter", BOLD), FLUSH, "above", id="in lower case"),
    ],
)
def test_text_that_a_line_goes_to(above, line, below, goes):
    assert _goes(above, line, below) == goes


def test_index_beside_a_line():
    # A little higher than the first line of the second text, and printed before the others.
    index = ("text 2", "2", {"x": 200, "size": 6, "step": 82.5})
    first = ("", *FLUSH[0][1:])
    read = _read([index, *_set(DONE, {}, {"step": -68.5}), first, *REST])
    assert FLUSH[0][1].rstrip("|") in read[0][1]
    assert read[1] == ("text", *_texts(DONE))


@pytest.mark.parametrize("x", [38, 310])
def test_line_numbers_beside_the_text(x):
    lines = [*FULL, ("text", "the work was over and nobody was on the lake|")]
    rows = []
    for number, (_box, words) in enumerate(lines, start=12):
        box = "text" if number < 15 else ""
        parts = [("", str(number), {"x": x}), (box, words, {})]
        parts.sort(key=lambda part: part[2].get("x", LEFT))
        rows += [parts[0], (*parts[1][:2], {**parts[1][2], "step": 0})]
    assert _read(rows) == [("text", *_texts(lines))]


def test_words_beside_a_line():
    # A little lower and printed before the others: the box that is wide enough for the line
    # holds them, too.
    words = ("", "Winter", {**BOLD, "x": 240, "step": 57})
    read = _read([words, *_set(FULL, {}, {"step": -43}), ("", "the work was over")])
    assert [label for label, _text in read] == ["text"]
    assert "Winter" in read[0][1]


def test_page_with_many_lines(monkeypatch):
    monkeypatch.setattr("bibr.ocr.lines_without_box._MAX_LOST_LINES", 100)
    labels = [("", f"Boat {n}", {"x": 330, "size": 4, "step": 5}) for n in range(100)]
    line = ("", "the work was over.", {"step": 14 - 5 * 99})
    assert _read([*FULL, *labels[:99], line])[0][1].endswith(line[1])
    line = ("", "the work was over.", {"step": 14 - 5 * 100})
    assert _read([*FULL, *labels, line]) == [("text", *_texts(FULL))]


def test_word_divided_between_two_columns():
    # The text layer makes one line of it, as high as the first column.
    beside = {"x": 330, "to": 430}
    rows = [
        *FULL[:2],
        ("text", "and showed it to each other on that Monda-|"),
        ("text 2", "y.", {"x": 330, "step": -28}),
        ("", "The second count was|", beside),
        ("text 3", "in winter, when the|", beside),
        ("text 3", "boats were in port.", {"x": 330}),
    ]
    assert _read(rows)[-1][1].startswith("The second count was\r\nin winter")


def test_several_lines_of_a_paragraph():
    more = [("text 2", *line[1:]) for line in FULL]
    text = [*INDENTED[:2], *more, FLUSH[2]]
    lost = [("", *line[1:]) for line in text]
    whole = _texts([*DONE, *text])
    assert [text for _label, text in _read([*DONE, *lost[:5], *text[5:]])] == whole
    assert [text for _label, text in _read([*DONE, *text[:1], *lost[1:]])] == whole


def test_raised_number():
    # The text layer breaks a line behind it.
    number = ("", "15", {"x": 134, "size": 6, "step": -6})
    lost = [
        ("", "The second count"),
        number,
        ("", "was in winter|", {"x": 144, "to": 210, "step": 6}),
    ]
    read = _read([*DONE, *lost, *REST])
    assert [label for label, _text in read] == ["text", "text"]
    assert read[1][1].startswith("The second count15")
    # In print the next words are those of another column.
    beside = {"x": 330, "to": 412}
    column = [
        ("text 2", "as soon as we saw|", {**beside, "step": 6}),
        ("text 2", "all of the boats|", beside),
    ]
    read = _read([*FULL, ("", "The second count"), number, *column])
    assert read[0][1].endswith("The second count15")


@pytest.mark.parametrize(
    ("above", "line", "below", "goes"),
    [
        pytest.param(FULL, ("Winter.", BOLD), FLUSH, "heading", id="bold"),
        pytest.param(FULL, ("Winter.", {"size": 12}), FLUSH, "heading", id="larger"),
        pytest.param(FULL, ("Counts in winter", ITALIC), FLUSH, "heading", id="italic"),
        pytest.param(FULL, ("2.1 Counts in winter",), FLUSH, "heading", id="with a number"),
        pytest.param(DONE, ("Counts in winter",), FLUSH, "heading", id="after a paragraph"),
        pytest.param(
            [("text", "The boats were counted.")],
            ("Counts in the winter",),
            FLUSH,
            "heading",
            id="after a text of one short line",
        ),
        pytest.param(DONE, ("Counts in winter and in the spring",), FLUSH, "heading", id="long"),
        pytest.param(
            [*FULL, ("text", 'they asked: "Is it over?"')],
            ("Counts in winter",),
            FLUSH,
            "heading",
            id="after a question",
        ),
        pytest.param(FULL, ("Counts in winter",), INDENTED, "above", id="in a paragraph"),
        pytest.param(
            [("footnote", "The boats were counted by two people.")],
            ("Counts in winter", {"step": 24}),
            _set(FLUSH, {}, {"step": 24}),
            "nowhere",
            id="after a note",
        ),
        pytest.param(DONE, ("Counts in winter.",), [], "above", id="full stop"),
        pytest.param(DONE, ("(from the shore)",), [], "above", id="bracket"),
        pytest.param(DONE, ("DOI 10.1000/lakes.2019",), [], "above", id="link"),
        pytest.param(FULL, ("in winter", BOLD), [], "above", id="lower case"),
        pytest.param(FULL, ("(12-14)", BOLD), [], "above", id="no word"),
        pytest.param(SHORT_TITLE, ("Counts", BOLD), FLUSH, "heading", id="after another heading"),
        pytest.param(DONE, ("Winter", {**BOLD, "step": 50}), [], "heading", id="far away"),
        pytest.param(DONE, ("Winter", {**BOLD, "step": 64}), [], "nowhere", id="too far away"),
        pytest.param(_set(FULL, BOLD), ("Monday.", BOLD), [], "above", id="bold text"),
        pytest.param(_set(FULL, ITALIC), ("Monday", ITALIC), [], "above", id="text in italics"),
        pytest.param(FULL, ("Monday Morning", BOLD), REST, "above", id="before lower case"),
        pytest.param(
            ENDED, ("Journal 11, 180-192", {"x": 90}), ENTRY_2, "above", id="end of a reference"
        ),
        pytest.param(
            FULL,
            ("Available online", {**BOLD, "step": 80}),
            [("footnote", "The boats were counted by two people.", {"step": 24})],
            "nowhere",
            id="beside a note",
        ),
        pytest.param(
            [*DONE, *SHORT_TITLE],
            ("On the lake", {"step": 24}),
            [],
            "nowhere",
            id="beside a heading only",
        ),
        pytest.param(
            [], ("OPEN ACCESS", BOLD), _set(FULL, {}, {"step": 30}), "nowhere", id="open access"
        ),
        pytest.param(
            [],
            ("Journal of Lakes", BOLD),
            [("doc_title", "How to count boats", {**BOLD, "size": 16, "step": 40})],
            "nowhere",
            id="above the title",
        ),
        pytest.param(
            [("doc_title", "How to count boats", {**BOLD, "size": 16})],
            ("Anna Muster and Bert Beispiel", {**BOLD, "step": 30}),
            _set(FULL, {}, {"step": 40}),
            "nowhere",
            id="authors",
        ),
        pytest.param(
            _set(DONE, {}, {"step": 490}),
            ("Page 3 of 12", {"step": 30}),
            [],
            "nowhere",
            id="margin",
        ),
        pytest.param(DONE, ("Table 2",), [], "nowhere", id="caption"),
        pytest.param(FULL, ("Table 2.",), [], "above", id="table at the end of a paragraph"),
    ],
)
def test_heading_that_a_line_is(above, line, below, goes):
    assert _goes(above, line, below) == goes


def test_caption_of_two_lines():
    lost = [("", "Table 2"), ("", "Boats of the lake")]
    assert [text for _label, text in _read([*DONE, *lost, *FLUSH])] == _texts([*DONE, *FLUSH])
    # The last line begins where the caption does, but far below it.
    lost = [("", "Table 2"), ("", *INDENTED[0][1:])]
    read = _read([*DONE, *lost, INDENTED[1], ("", *FLUSH[2][1:])])
    assert [text for _label, text in read] == _texts([*DONE, *INDENTED])


@pytest.mark.parametrize(
    ("rows", "texts"),
    [
        pytest.param(
            [
                *DONE,
                ("", "Measures", {**BOLD, "x": 160, "step": 24}),
                ("paragraph_title", "Boats", {**BOLD, "step": 24}),
                *FLUSH,
            ],
            ["The boats", "Measures", "Boats", "The second"],
            id="above another heading",
        ),
        pytest.param(
            [
                *DONE,
                ("", "Measures", {**BOLD, "step": 24}),
                *_set(FLUSH, {"x": 330, "to": 580}, {"step": -66}),
                ("footnote", "1 The lake is a small one.", {"step": 100}),
            ],
            ["The boats", "Measures", "The second", "1 The lake"],
            id="at the end of a column",
        ),
        pytest.param(
            [
                *DONE,
                *_set(FLUSH, {}, {"step": 100}),
                ("", "Measures", {**BOLD, "x": 330, "step": -120}),
                ("text 3", "Another column|", {"x": 330, "to": 405, "step": 24}),
                ("text 3", "of this page", {"x": 330}),
            ],
            ["The boats", "The second", "Measures", "Another"],
            id="in the second column",
        ),
        pytest.param(
            [
                *DONE,
                ("", "Measures", {**BOLD, "step": 24}),
                ("formula", "x = 2 y + 3 z", {"x": 110, "step": 24}),
                ("text 2", "With all boats.", {"step": 24}),
            ],
            ["The boats", "Measures", "", "With all"],
            id="above a formula",
        ),
        pytest.param(
            [
                *DONE,
                ("paragraph_title", "Results", {**BOLD, "x": 200, "step": 24}),
                ("", "Measures", {**BOLD, "step": 24}),
            ],
            ["The boats", "Results", "Measures"],
            id="below another heading",
        ),
    ],
)
def test_place_of_a_heading(rows, texts):
    read = [text for _label, text in _read(rows)]
    assert [text[: len(start)] for text, start in zip(read, texts, strict=True)] == texts


def test_line_below_a_new_heading():
    # Wide lines: the box of the first text would have to hold the heading to reach the line.
    wide = [_set(rows, {"step": 28}) for rows in (DONE, FLUSH)]
    lost = [("", "Methods", {**BOLD, "x": 170, "step": 20}), ("", "at the lake.", {"step": 20})]
    read = _read([*wide[0], *lost, *_set(wide[1], {}, {"step": 64})])
    assert [text for _label, text in read] == [*_texts(DONE), "Methods", *_texts(FLUSH)]


def test_heading_in_chinese():
    # Made of single signs, for the standard fonts of a PDF have no Chinese ones.
    rows = [
        "湖上的船由两个人从岸边清点，他们把数字写在纸上，",
        "晚上再互相核对。",
        "冬天的船",
        "第二次清点在冬天进行，那时船都停在港口，湖面上有",
        "好几个星期没有人，所以清点的人只用了一个上午就把",
        "所有的船都数完了。",
    ]
    signs = []
    for row, words in enumerate(rows):
        base = HEIGHT - 100 - 14 * row
        edges = ((LEFT + 10 * k, base, LEFT + 10 * k + 10, base + 10) for k in range(len(words)))
        signs += [*zip(words, edges, strict=True), ("\n", (0.0, 0.0, 0.0, 0.0))]
    boxes = [(90, 114), (132, 170)]  # the first two lines and the last three
    regions = [
        {"label": "text", "bbox_2d": [100, 1000 * top / HEIGHT, 900, 1000 * bottom / HEIGHT]}
        for top, bottom in boxes
    ]
    _take_up(_Page(signs, (0.0, 0.0, WIDTH, HEIGHT), regions, lambda _box: None))
    assert [region["label"] for region in regions] == ["text", "paragraph_title", "text"]


def test_line_that_a_box_holds_in_part():
    line = ("text 3", "the work was over and nobody was there", {"part": 0.2})
    assert _read([*FULL, line])[0] == ("text", *_texts(FULL))


def test_line_beside_the_print_of_another_box():
    line = ("", "(for all boats)", {"x": 220, "step": 56})
    formula = ("formula", "x = 2 y", {"x": 120})
    read = _read([line, *_set(FULL, {}, {"step": -42}), formula])
    assert read[0] == ("text", *_texts(FULL))


def test_code_past_unicode(monkeypatch):
    get_unicode = pdfium_raw.FPDFText_GetUnicode

    def read(raw, index):
        code = get_unicode(raw, index)
        return 0x110000 if code == ord("x") else code

    monkeypatch.setattr(pdfium_raw, "FPDFText_GetUnicode", read)
    text = _read([*FULL, ("", "xi six boxes.")])[0][1]
    assert text.endswith("\ufffdi si\ufffd bo\ufffdes.")


def test_page_without_a_box():
    assert _read([("", "The boats were counted.")]) == []


@pytest.mark.parametrize(("turn", "calls"), [(0, 1), (90, 0)])
def test_turned_page(monkeypatch, turn, calls):
    seen = []
    monkeypatch.setattr("bibr.ocr.pdf_inspection.take_up_lines", lambda *args: seen.append(args))
    _inspect(FULL, turn)
    assert len(seen) == calls


def test_failure(monkeypatch):
    def fail(*_args):
        raise RuntimeError("bad line")

    monkeypatch.setattr("bibr.ocr.pdf_inspection.take_up_lines", fail)
    pages = _inspect([*FULL, ("", "the work was over.")])
    assert pages.component_errors == {"lines_without_box:0": "RuntimeError: bad line"}
    assert _boxes(pages) == [("text", *_texts(FULL))]


def _build_multi_page_pdf(
    pages_rows: list[list[tuple]], *, turns: list[int] | None = None
) -> tuple[bytes, list[list[dict]]]:
    doc = pypdfium2.PdfDocument.new()
    layouts: list[list[dict]] = []
    for page_idx, rows in enumerate(pages_rows):
        page = doc.new_page(WIDTH, HEIGHT)
        boxes: dict[str, list[tuple]] = {}
        baseline = 100.0
        for box, words, *more in rows:
            how = {**USUAL, **(more[0] if more else {})}
            baseline += how["step"]
            x, size = how["x"], how["size"]
            right = _draw(doc, page, words, baseline, how)
            if box:
                right = x + how["part"] * (right - x)
                edges = (x, baseline - 0.8 * size, right, baseline + 0.3 * size)
                boxes.setdefault(box, []).append(edges)
        if turns and turns[page_idx]:
            page.set_rotation(turns[page_idx])
        pdfium_raw.FPDFPage_GenerateContent(page.raw)
        page.close()
        regions = []
        for name, parts in boxes.items():
            x0, y0, x1, y1 = (f(p[k] for p in parts) for k, f in enumerate((min, min, max, max)))
            bbox = [1000 * x0 / WIDTH, 1000 * y0 / HEIGHT, 1000 * x1 / WIDTH, 1000 * y1 / HEIGHT]
            regions.append(
                {"label": name.rstrip(" 0123456789"), "task_type": "text", "bbox_2d": bbox}
            )
        layouts.append(regions)
    buf = io.BytesIO()
    doc.save(buf)
    doc.close()
    return buf.getvalue(), layouts


def test_page_three_without_ref_geometry_primes_char_boxes_and_recovers_lines(monkeypatch):
    """Page >= 3 with ``include_doc_layer=False, text_layer=None, include_ref_geometry=False``
    must prime raw char boxes before ``take_up_lines`` and match the ref-geometry route."""
    from bibr.ocr import pdf_inspection

    page3_rows = [
        *FULL,
        ("", "the work was over."),
        ("", "Winter counts", {**BOLD, "step": 24}),
        *_set(FLUSH, {}, {"step": 20}),
    ]
    pdf_bytes, layouts = _build_multi_page_pdf([DONE, DONE, page3_rows])

    seen_cache: list[tuple[int, int]] = []
    real_take_up = pdf_inspection.take_up_lines

    def spy_take_up(textpage, crop_box, regions, page_cache):
        seen_cache.append((len(page_cache.get("codes") or ()), len(page_cache.get("boxes") or ())))
        return real_take_up(textpage, crop_box, regions, page_cache)

    monkeypatch.setattr(pdf_inspection, "take_up_lines", spy_take_up)

    no_ref = inspect_pdf(
        pdf_bytes,
        layouts,
        fill_native_text=True,
        include_outline=False,
        include_ref_geometry=False,
        include_doc_layer=False,
        text_layer=None,
        min_chars=3,
        min_printable_ratio=0.85,
    )
    with_ref = inspect_pdf(
        pdf_bytes,
        layouts,
        fill_native_text=True,
        include_outline=False,
        include_ref_geometry=True,
        include_doc_layer=False,
        text_layer=None,
        min_chars=3,
        min_printable_ratio=0.85,
    )

    assert not no_ref.component_errors
    assert not with_ref.component_errors
    # All 3 pages in both runs received non-empty codes and char boxes before take_up_lines.
    assert len(seen_cache) == 6
    assert all(codes > 0 and boxes > 0 for codes, boxes in seen_cache)
    assert seen_cache[:3] == seen_cache[3:]

    page3 = no_ref.layout_results[2]
    assert [(r["label"], r.get("content") or "") for r in page3] == [
        ("text", *_texts(DONE)),
        ("paragraph_title", "Winter counts"),
        ("text", *_texts(FLUSH)),
    ]
    # Post-mutation style/font prep ran on the newly added heading without duplicating text.
    heading = page3[1]
    assert heading.get("_print_style") is not None
    assert heading["_print_style"][1] >= 6
    assert "Winter counts" not in page3[2]["content"]
    assert no_ref.layout_results == with_ref.layout_results


def test_rotated_page_without_ref_geometry_fills_text_and_skips_take_up_lines(monkeypatch):
    from bibr.ocr import pdf_inspection

    pdf_bytes, layouts = _build_multi_page_pdf(
        [DONE, DONE, [*FULL, ("", "the work was over.")]], turns=[0, 0, 90]
    )
    called_pages = []
    real_take_up = pdf_inspection.take_up_lines

    def spy_take_up(textpage, crop_box, regions, page_cache):
        called_pages.append(len(page_cache.get("codes") or ()))
        return real_take_up(textpage, crop_box, regions, page_cache)

    monkeypatch.setattr(pdf_inspection, "take_up_lines", spy_take_up)

    inspection = inspect_pdf(
        pdf_bytes,
        layouts,
        fill_native_text=True,
        include_outline=False,
        include_ref_geometry=False,
        include_doc_layer=False,
        text_layer=None,
        min_chars=3,
        min_printable_ratio=0.85,
    )
    assert not inspection.component_errors
    # Only the two upright pages (0 and 1) run take_up_lines; rotated page 2 is skipped.
    assert len(called_pages) == 2
    assert all(count > 0 for count in called_pages)
    assert len(inspection.layout_results[2]) == 1


def test_newly_recovered_heading_above_existing_paragraph_preserves_order_and_styles():
    rows = [
        ("", "Methods", {**BOLD, "step": 24}),
        *_set(FLUSH, {}, {"step": 20}),
    ]
    pages = _inspect(rows)
    assert not pages.component_errors
    regions = pages.layout_results[0]
    assert [(r["label"], r.get("content") or "") for r in regions] == [
        ("paragraph_title", "Methods"),
        ("text", *_texts(FLUSH)),
    ]
    assert regions[0].get("_print_style") is not None
    assert regions[0]["_print_style"][1] >= 6
    assert "Methods" not in regions[1]["content"]


def test_overlapping_paragraphs_on_page_three_without_ref_geometry_emit_shared_line_once():
    """Two vertically overlapping paragraphs holding the same printed line on page 3
    with ``include_ref_geometry=False`` keep that line exactly once after shared-line resolution."""
    from bibr.ocr.shared_lines import read_shared_lines_once

    shared = "the shared boundary line between the two paragraphs."
    page3_rows = [
        *FULL,
        ("text", shared),
        *FLUSH,
    ]
    pdf_bytes, layouts = _build_multi_page_pdf([DONE, DONE, page3_rows])
    for region in layouts[2]:
        region["native_label"] = region["label"]
    # Extend the second paragraph's top edge up so both boxes cover ``shared``.
    top_box = layouts[2][0]["bbox_2d"]
    bot_box = layouts[2][1]["bbox_2d"]
    bot_box[1] = top_box[3] - 18.0

    inspection = inspect_pdf(
        pdf_bytes,
        layouts,
        fill_native_text=True,
        include_outline=False,
        include_ref_geometry=False,
        include_doc_layer=False,
        text_layer=None,
        min_chars=3,
        min_printable_ratio=0.85,
    )
    assert not inspection.component_errors
    read_shared_lines_once(inspection.layout_results[2])
    contents = [r.get("content") or "" for r in inspection.layout_results[2]]
    assert sum(shared in text for text in contents) == 1
    assert sum(shared.rstrip(".") in text for text in contents) == 1


def test_short_wrapped_doi_tail_below_doi_box_is_taken_up():
    rows = [
        ("paragraph_title", "DOI", {"x": 360, "to": 420}),
        ("text", "10.37651/aujlps.2024.151911.131", {"x": 325, "to": 475, "step": 13}),
        ("", "1", {"x": 398, "to": 404, "step": 12.5}),
        ("text 2", "Submitted: 26/7/2024", {"x": 325, "to": 430, "step": 16}),
    ]
    read = _read(rows)
    assert read[1] == ("text", "10.37651/aujlps.2024.151911.131\r\n1")


def test_short_unboxed_digit_below_plain_text_stays_out():
    rows = [
        ("text", "Regular sentence without any link or identifier.", {"x": 100, "to": 350}),
        ("", "1", {"x": 200, "to": 206, "step": 12.5}),
    ]
    read = _read(rows)
    assert read == [("text", "Regular sentence without any link or identifier.")]


def test_short_unboxed_digit_below_inline_link_with_trailing_prose_stays_out():
    rows = [
        ("text", "See https://example.org/protocol for details.", {"x": 100, "to": 350}),
        ("", "12", {"x": 200, "to": 212, "step": 12.5}),
    ]
    read = _read(rows)
    assert read == [("text", "See https://example.org/protocol for details.")]
